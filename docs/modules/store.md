# Module: store (GGUF parser, resident weights, expert cache, engram fetcher, memory guard)

Files: `src/gguf/gguf.{hpp,cpp}`, `src/store/{io_pool,weights,experts(.mm),policy,engram,memguard}.*`, `src/store/prefetch_policy.hpp`,
CPU tests (`cpu` label) `tests/test_gguf.cpp`, `tests/test_store_engram.cpp`, `tests/test_store_engram_tickets.cpp`, `tests/test_store_io_pool.cpp`, `tests/test_store_memguard.cpp`, `tests/test_store_policy.cpp`, `tests/test_memguard_arena.cpp`, `tests/test_prefetch_policy.cpp`, `tests/test_lease_release.cpp`,
Metal tests (`metal_gpu` label) `tests/test_store_{weights,experts}.mm`, benches `bench/{experts_io,engram_io,weights_load}.mm`.
Everything is written from scratch (C++20 / ObjC++). No mmap of model data on any hot path: all model I/O is
`pread` on `F_NOCACHE` fds through a thread pool, landing directly in page-aligned memory wrapped as no-copy shared
MTLBuffers.

## 1. GGUF parser (`ms::Gguf`)

```cpp
ms::Gguf g(ms::Gguf::default_model_path());   // any split path -> all 5 splits ($MACSEEK_MODEL overrides)
g.get_i64("deepseek41.block_count"); g.get_arr_str("tokenizer.ggml.tokens"); g.get_arr_i64("deepseek41.engram.token_map");
g.get_arr_f32("deepseek41.swiglu_clamp_exp"); const ms::KvValue* v = g.kv("...");   // typed: type/arr_type, i/u/f/s, ai/af/as/aa
const ms::TensorInfo& t = g.at("blk.0.attn_q_b.weight");  // type, n_dims, ne[4] (ggml order), nbytes, split, ABSOLUTE offset
g.fd(split) /* page-cached */; g.fd_nocache(split) /* F_NOCACHE + F_RDAHEAD 0 */; g.file_size(split); g.alignment();
ms::type_info(GType) / type_bytes(GType, n) / type_name(GType)   // all ggml types incl. IQ1_S 256/50, IQ2_XXS 256/66, IQ4_NL 32/18
ms::pread_full(fd, dst, len, off)                                  // EINTR/short-read safe
```
Merged metadata (first occurrence wins, insertion order kept), nested arrays supported, data offset =
align_up(header end, general.alignment (default 32)). Parse of all 5 headers (129280 tokens + 127741 merges + 129280
token_map) takes **~8 ms**. `test_gguf` checks all **1043/1043** tensors against `docs/tensors.txt` (name, type, dims,
nbytes, file, absolute offset) plus typed metadata spot checks.

## 2. Resident weights (`ms::Weights`, `ms::TokenEmbd`)

```cpp
ms::Weights w(g);                                  // WeightsOptions::from_env(): MACSEEK_EMBD_RESIDENT, _WEIGHTS_THREADS, _WEIGHTS_MLOCK
const ms::WTensor& q = w.at("blk.0.attn_q_b.weight");   // {name, type, n_dims, ne[4], nbytes, Buffer buf, void* host, info}
w.buffers();                                       // MTLBuffers (for a residency set)
w.repack([](const WTensor& src, WTensor& out) { ...; return true; });   // per-tensor hook; frees replaced arena pages
ms::TokenEmbd te(g, &w); te.fetch(tokens, n, dst); // n x te.row_bytes() rows (Q6_K/Q5_K/Q8_0/BF16/F16; 4200 B for Q6_K)
```
- Loads every tensor except `*_exps`, `per_layer_token_embd` and (by default) `token_embd`: **921 tensors, 6.154 GiB**.
- Tensors are grouped into contiguous file runs (gaps <= 256 KiB merged). Each run goes into the arena at a
  16 KiB-aligned position with `dst == file offset mod 16 KiB`, so every pread is 16 KiB-aligned on both sides and every
  tensor keeps its 32 B GGUF alignment. One anonymous mmap, wrapped into MTLBuffers of <= min(maxBufferLength, 16 GiB);
  a run never straddles two buffers.
- **token_embd is pread-on-demand (default).** Supports all 5 `embed_supported` formats (`Q6_K`, `Q5_K`, `Q8_0`, `BF16`,
  `F16`; e.g. 4200 B/row for `Q6_K`). Decode needs 1 row per token, issued right after sampling
  (~0.1 ms, cached fd: hot tokens stay in the *reclaimable* OS page cache); prefill batches rows in parallel. Making
  it resident would pin 518 MiB, i.e. ~70 expert slots (~1.3% of the arena), for a lookup that touches 0.0008% of it.
  `MACSEEK_EMBD_RESIDENT=1` switches it to resident (memcpy rows).
- **The arena is wired (`mlock`) before the reads by default** (`MACSEEK_WEIGHTS_MLOCK=0` to disable; RLIMIT_MEMLOCK is
  unlimited here). Measured: without it, macOS compressed ~4.8 GB of the freshly DMA-filled weights within a second
  (rss 1.39 GiB vs footprint 6.18 GiB). That's a silent decompression tax on the first GPU passes, and it comes back
  under pressure.

## 3. Expert cache (`ms::ExpertCache`)

```cpp
ms::ExpertLayout L = ms::ExpertLayout::from_gguf(g);  // per layer: {fd, base, stride, len, type} for gate/up/down
ms::ExpertCacheOptions o = ms::ExpertCacheOptions::from_env();
o.arena_bytes = ms::recommend_arena_bytes(planned_other);   // see §5
ms::ExpertCache cache(L, o);

// decode / verify, per layer, after the router: misses are read in parallel at high priority; returns at once
// n_firm < n: ids[n_firm..n) are speculative drafts (loaded cold, no LFU bump until commit_access() post-verify)
ms::ExpertLease lease = cache.ensure(layer, ids, n, n_firm);
lease.wait_gu();                    // Two-Phase I/O: returns as soon as gate+up chunks finish while down streams
lease.encode_wait(cmdbuf);          // GPU waits io_event >= lease.ticket (ticket 0 = all hits, no wait)  -- or lease.wait() on CPU
lease.views[i].mat[k]               // ms::Buffer for gate(0)/up(1)/down(2); .gpu[k] = GPU address; .type[k]
lease.release_after(cmdbuf);        // slot refs dropped by the command buffer's completion handler (call before commit)

cache.commit_access(layer, ids, n); // commit LFU counts for accepted speculative tokens post-verify
cache.prefetch(layer_next, predicted_ids, n, max_miss);   // low priority; promoted to high if ensure() asks for it
cache.cancel_unused_prefetches(layer);                    // drop stale queued prefetches for layer l
cache.record_weights(layer, counts, 384);                 // token-weighted prefill LFU counts
cache.pin_layer_resident(layer, keep_per_layer, min_cls); // balanced per-layer scan-resistant prefill pinning
cache.pin(layer, ids, n);                                 // never evicted
auto st = cache.stream(layer, ids, n);                    // prefill bulk mode, see below
cache.layer_stats(l) / total_stats() / stats_report() / write_routing_stats(path)
```

**Slots and size classes.** A slot is gate+up+down of one (layer, expert). Expert e's matrix is the e-th contiguous
slab (nbytes/384) of each 3D tensor. Each matrix is placed in the slot at `file offset mod 16 KiB` inside a
16 KiB-rounded region, so the 16 KiB-aligned read lands in place (no copy, no bounce buffer). Region sizes are
computed exactly (max over the 384 experts) per layer. Layers with identical regions form a class with its own pool:

| class | layers | gate/up/down | data | slot | slots/layer @ 40 GiB |
|---|---|---|---|---|---|
| 0 | 0-19 (20) | IQ1_S/IQ1_S/IQ1_S | 6.912 MB | 6,979,584 B | 141 |
| 1 | 20-29, 35-38 (14) | IQ1_S/IQ1_S/IQ2_XXS | 7.649 MB | 7,716,864 B | 141 |
| 2 | 30-34, 39 (6) | IQ2_XXS x3 | 9.124 MB | 9,191,424 B | 141 |

Padding is <1% (vs 25% if every slot were 9.19 MB). At 40 GiB: 5640 slots = 36.7% of all experts. Without routing
stats the arena is split as equal slots per layer. With a routing-statistics file it is split greedily by
count/byte over all (layer, expert), with a floor of 16 slots per layer. Pools are split into MTLBuffers of
<= min(maxBufferLength, 8 GiB) whole slots (`cache.buffers()` gives them for a residency set). With
`prefault` (default on), every arena page is touched at startup by 8 threads, which keeps zero-fill page faults
(~2 µs per 16 KiB page, ~1 ms per expert) off the miss path. `wire` (`MACSEEK_ARENA_MLOCK=1`) mlocks the arena
instead, so it is never compressed or paged out. Recommended in production once the arena is sized with memguard
(not default, because wiring ~40 GB fails loudly if memory is short).

**Safety (never evict what the GPU uses).** A slot can be evicted only if it is Ready, has refcount 0 and is not
pinned. `ensure()` takes a ref per returned view; refs are dropped by `release()` / the lease destructor /
`release_after(cmdbuf)` (Metal completion handler). If every slot of a class is held, `ensure()` blocks (and aborts
after 30 s with a message). Tested with a command buffer held open on an event: 80 churning misses never evict its slots,
and they become evictable after completion.

**I/O & Two-Phase `GU-first` scheduling.** `IoPool`: N workers (default 8) each issue one blocking pread (queue depth = N)
with `cv_.notify_all()` on multi-chunk demand batches to wake all workers in parallel. Two priority queues (demand,
prefetch), FIFO across requests, with `GU-first` chunk ordering (`read_chunk` default **384 KiB**, 16 KiB aligned):
every expert's `gate+up` chunks are queued ahead of `down` chunks, and per-slot atomics (`slot_gu_ready_` / `slot_ready_`)
allow `lease.wait_gu()` to release GPU `RoutedGu` while the SSD finishes reading `RoutedDown`. Options: `align`
(16384 default; 1 = exact ranges), `read_chunk` (default 384 KiB; 0 = one pread per matrix).

**GPU sync.** Leases that must wait get monotonically increasing tickets. `io_event()` (MTLSharedEvent) is signaled
with the highest ticket whose lease *and all earlier leases* are complete. So one command buffer can be encoded and
committed before the reads finish (`encodeWaitForEvent`). CPU `lease.wait()` waits per slot, so it never waits on
unrelated leases.

**Policies** (`PolicyKind` or a custom `EvictionPolicy` subclass via `o.custom_policy`): `LRU` (O(1) intrusive list
per class); `LFU` with aging (counts per (layer, expert) survive eviction, x`lfu_decay` every `lfu_period` accesses;
victim = least frequent of 64 random candidates, `lfu_sample=0` = exact scan); `Static` = frequency-pinned set from a
routing-statistics file (top `pin_fraction`=85% of each class's slots pinned and preloaded at startup, the rest LRU).
Pinned slots leave the policy's candidate lists, so victim search stays O(1). Stats file format: one line per layer
(40), 384 whitespace-separated counts, `#` comments; `write_routing_stats()` dumps the observed demand counts in
the same format.

**Bulk stream (prefill).** `cache.stream(layer, ids, n)` -> `ExpertStream`. Cached experts are served from the cache
(one lease, `items()[0..n_cached)`). Misses go in file order through a ring of `ring_slots` staging slots (separate
memory, sized for the largest class), loaded by a feeder thread on the same pool while the GPU consumes them. Protocol
per ring item i, in order: GPU `encode_wait_ready(cb,i)` -> kernels -> `encode_consumed(cb,i)` (between compute
encoders), or CPU `wait_ready(i)` / `consumed(i)`. The feeder overwrites a ring slot only after its previous occupant was
consumed. Values are contiguous, so a group of g items can wait on the last one and signal the last one. Tested with a
real Metal kernel reading 32 streamed experts through a 3-slot ring in a single command buffer. Rules: consume every
ring item, and don't mix CPU `consumed()` with GPU `encode_consumed()`.

**Stats per layer:** hits, misses, inflight_hits (present but still loading), prefetch issued/used/wasted, evictions,
bytes_read, streamed/stream_bytes, stall_ms (CPU time blocked in wait / wait_ready).

## 4. Engram fetcher (`ms::EngramFetcher`)

```cpp
ms::EngramFetcher ef(g);   // EngramOptions::from_env(): MACSEEK_ENGRAM_THREADS (QD), _MODE=exact|4k|16k, _CACHE_MB, _CACHE_OPT
auto tk = ef.fetch(rows, n, dst);   // async: row i -> dst + i*ef.row_bytes() (dst = contents of a shared MTLBuffer)
tk.wait();                          // or ef.fetch_sync(...)
```
Rows (global ids into the `[256 x 768022850]` `per_layer_token_embd` table, supporting all 9 `engram_row_supported`
formats: `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`, `F8_E4M3`; `ef.row_bytes()` varies by format,
e.g. 144 B for `IQ4_NL`) are sorted and deduped. When `per_layer_token_embd.weight` is absent from the main model GGUF,
`ds41.mm` loads a standalone external Engram GGUF via `--engram`, `MACSEEK_ENGRAM`, `MACSEEK_ENGRAM_GGUF`, or
`find_engram_path()` (`src/core/model_path.hpp`, probing `$MACSEEK_MODEL_DIR`, the model directory, its parent, and
adjacent `engram/` folders for `*engram*.gguf`). Repeats come from a set-associative
8-way LRU row cache (default 512 MiB, 256 128-byte aligned `Stripe` locks and per-stripe LRU clocks, no allocations).
With `MACSEEK_ENGRAM_CACHE_OPT` (default `true`; `0` rolls back to power-of-two set counts and bitmask indexing),
`cache_sets()` uses exact non-power-of-two set counts sized to `cache_bytes / (8 * row_bytes)` with fast range reduction
(`((__uint128_t)h * n_sets) >> 64`). Misses become preads on the pool. In 4k/16k
modes, misses sharing or abutting a block are merged into one read (<= 64 KiB) and read into worker scratch, then
scattered. A prompt's rows can be fetched asynchronously while layer 0 runs (the hashes depend only on token ids).

## 5. Memory guard (`ms::mem_status`, `ms::compute_arena_budget`, `ms::recommend_arena_bytes`)

`mem_status()` gives total / free / inactive / speculative / purgeable / file-backed / active / wired / compressed
(host_statistics64), swap used/total (`vm.swapusage`), and this process's RSS and phys_footprint (TASK_VM_INFO).
`compute_arena_budget(req)` sizes the startup expert arena from `MemStatus`, Metal's `Device::recommended_working_set()`,
`planned_other`, `headroom`, `gpu_margin`, optional caps, and the model's 100% coalesced expert working set
(`ExpertLayout::coalesced_working_set_bytes()`). `recommend_arena_bytes(planned_other, headroom = 8 GiB, cap)` remains
available for simple callers. `swap_grew(before, after)` is for run hygiene.

**Portable startup sizing (`MACSEEK_AUTO_ARENA=1`, opt-in; default `0`):**
By default (`MACSEEK_AUTO_ARENA=0`), `ds41.mm` preserves the validated `45.5 GiB` arena cap and `60.0 GiB` GPU budget
while still routing through `compute_arena_budget()` so `gpu_budget - self_footprint - planned` clamps cleanly to `0` on
underflow. Opting in with `MACSEEK_AUTO_ARENA=1` queries `Device::get().recommended_working_set()`, subtracts
`MACSEEK_GPU_MARGIN_GB` (default `1.0` GiB) for Metal runtime buffers, clamps to both
`available - MACSEEK_HEADROOM_GB - MACSEEK_PLANNED_GB` (defaults `3.0` / `2.0` GiB) and
`gpu_budget - self_footprint - planned`, and caps at the model's 100% coalesced working set so high-memory Macs do not
over-allocate unused slots. In auto mode, unset or `0` `MACSEEK_ARENA_CAP_GB` / `MACSEEK_GPU_BUDGET_GB` are automatic;
positive values act as explicit ceilings, and `MACSEEK_ARENA_GB` overrides sizing in both modes. Multi-configuration
64GB+ Mac hardware runs beyond the 64 GB baseline are untested until verified locally.

**Measured baseline (reference 64GB+ Mac with `iogpu.wired_limit_mb=62259`, 60 GiB unified GPU budget):**
With `MACSEEK_GPU_BUDGET_GB=60.0`, `MACSEEK_ARENA_CAP_GB=45.5`, `MACSEEK_PLANNED_GB=2.0`, and `MACSEEK_HEADROOM_GB=3.0`,
measured **`45.40 GiB`** actual arena (**6,440 slots = 41.9%** of Unsloth 1214 `UD-IQ1_S` experts: 3,220 / 2,254 / 966
across classes 0/1/2), ~56.4 GiB peak footprint, and `swap_grew=false`. Check `vm.swapusage` before and after runs when
tuning higher caps.

## 6. Tests (ctest; `cpu` tests verified on Linux/macOS, `metal_gpu` tests require a 64GB+ Mac with Metal 4)

Portable CPU tests (`ctest -L cpu`):
- `test_gguf` (`tests/test_gguf.cpp`): malformed-file and bounds-validation coverage (`type_bytes` divisibility/overflow, `TensorInfo::nelements()` validation/overflow, missing/empty/truncated files, oversized strings/arrays); when the model is present, 1043/1043 tensors match `docs/tensors.txt` plus typed metadata (bool, f32, string, int/float/string
  arrays, u64 multipliers, 43-item compress_ratios, chat template).
- `test_store_engram` (`tests/test_store_engram.cpp`): synthetic table, all 3 modes. Covers: dedupe, cache hits (no reads on repeat), batch of
  20000 rows, last row at EOF, no-cache mode, exact non-power-of-two `cache_sets()` for 144 B (`IQ4_NL`) / 272 B (`Q8_0`) rows, `MACSEEK_ENGRAM_CACHE_OPT` rollback, 128-byte `Stripe` alignment, `uint32_t` clock-wraparound LRU eviction, and 16-thread concurrent cache stress. Plus 48 real rows per mode vs plain preads when the model is present.
- `test_store_engram_tickets` (`tests/test_store_engram_tickets.cpp`): concurrent `EngramFetcher::Ticket` (`tk0` / `tk1`) completion ordering on disjoint buffer slices across all read modes, with/without row cache, and repeated buffer reuse.
- `test_store_io_pool` (`tests/test_store_io_pool.cpp`): `IoPool` priority scheduling, mixed promote+submit shared `batch_id` two-phase `wait_gu()` ordering, `on_chunk` scratch path, error accounting, multi-threaded integrity, and parallel worker wake-up.
- `test_store_memguard` (`tests/test_store_memguard.cpp`): device-aware startup arena budgeting (`compute_arena_budget()` + `ExpertLayout::coalesced_working_set_bytes()`).
- `test_store_policy` (`tests/test_store_policy.cpp`): `policy_name()`, `make_policy()`, `LruPolicy`, and `LfuPolicy` (ranking, tie-breaking, aging, sampled probing + full-scan fallback, layer/bulk weights, cold inserts, and empty/non-evictable paths).
- `test_memguard_arena` (`tests/test_memguard_arena.cpp`): guardrail tests for `memguard` arena sizing across 64, 96, 128, and 192 GiB profiles and `0.00 MB` swap-growth invariants.
- `test_prefetch_policy` (`tests/test_prefetch_policy.cpp`): slot-aware decode/verify prefetch policy (`MACSEEK_PF_SLOT_AUTO`, `MACSEEK_PF_LARGE_SLOT_MB`, explicit env override precedence, `qdepth_cap` admission, and 2,560-slot MXFP4 LFU simulation).
- `test_lease_release` (`tests/test_lease_release.cpp`): rolling prior-layer `ExpertLease` release (`MACSEEK_LEASE_RELEASE_EARLY`), peak pinned-slot bounds in `n=1` decode / `n=8` verify, final-layer retention, and LFU eviction recovery.

Metal GPU tests (`ctest -L metal_gpu`, macOS Metal 4 only):
- `test_store_experts` (`tests/test_store_experts.mm`): synthetic 2-class expert file with byte-exact checks. Covers: miss/hit/data/stats, io_event
  GPU wait, LRU order, in-use protection (held lease + a GPU command buffer blocked on an event), prefetch
  used/wasted, demand on a still-loading prefetch (promotion), LFU keeps a hot expert where LRU does not, static pinning from a stats file (+ stats write/read),
  alignment {1, 4K, 16K} x chunk {whole, 16K, 1M}, mlock-wired arena, stream with a CPU consumer (cached + ring, file order, ring reuse
  across layers), stream with a GPU consumer (Metal kernel, 3-slot ring, one command buffer). Plus 5 real experts from
  all 3 classes vs plain preads.
- `test_store_weights` (`tests/test_store_weights.mm`): subset load (layers 0-1 + globals, 0.96 GB, 2 MTLBuffers) byte-exact vs pread; repack hook;
  TokenEmbd rows; memguard.

## 7. Benchmarks (real SSD; page-cache hygiene: experts/rows resident in the page cache (mincore) are avoided and nothing is read twice)

All runs held the model lock (exclusive SSD). Raw outputs: `docs/modules/store-bench/*.txt`.

**Resident weights (`bench_weights_load`, 921 tensors, 6.154 GiB, 6.609 GB read incl. 16 KiB rounding).**
Caveat: every run happened right after llama.cpp oracle/baseline runs that mmap the model. A mincore check showed
**100% of the weight pages in the page cache**, and F_NOCACHE preads are served from cached pages. So these are *warm*
numbers (memory copy + VM cost), not SSD numbers. They are still valid for comparing the variants:

| config (warm page cache) | load | GB/s | after load |
|---|---|---|---|
| 8 thr x 8 MiB, no mlock | 986 ms | 6.70 | rss 1.39 GiB / footprint 6.18: **~4.8 GB compressed by macOS within 1 s** |
| 16 thr x 16 MiB, mlock after read | 1201 ms + 1179 ms mlock | 5.50 | rss 6.16 = footprint 6.18 (wired) |
| 8 thr x 8 MiB, prefault (touch) first | 2383 ms | 2.77 | rss 0.63: idle zero pages compressed, then refaulted |
| **8 thr x 8 MiB, mlock BEFORE read (default)** | **614 ms** (372 mlock + 242 read) | 10.8 | rss 6.18 = footprint 6.18, nothing compressed |

So wiring before the reads is both the fastest and the only variant that stays uncompressed. It is the default
(`MACSEEK_WEIGHTS_MLOCK=0` to disable). A cold start should be ~6.6 GB / ~11.5 GB/s sequential ≈ 0.6 s + 0.37 s mlock
≈ **1 s**, but that was not measured: the model lock was busy. `bench_weights_load` now prints the page-cache
residency first, so a cold run qualifies itself.

**Expert misses (`bench_experts_io lat`): 6 cold misses in one random layer, ensure() -> lease.wait() (12-20 iters per
config, 41-55 MB per call):**

| threads | chunk | align | p50 ms | p90 ms | eff GB/s | ensure() call | CPU / miss |
|---|---|---|---|---|---|---|---|
| 8 | 1 MiB | 16K | 3.65 | 3.82 | 12.3 | 4.4 µs | **339 µs** |
| 16 | 1 MiB | 16K | 3.75 | 4.07 | 11.6 | 3.6 µs | 766 µs |
| 16 | whole matrix | 16K | 4.00 | 4.56 | 11.6 | 3.5 µs | 1293 µs |
| 16 | 256 KiB | 16K | 3.67 | 4.33 | 12.6 | 4.3 µs | 630 µs |
| 16 | 1 MiB | exact (1) | 3.58 | 3.92 | 12.1 | 6.2 µs | 1084 µs |
| 16 | whole matrix | exact (1) | 3.88 | 4.85 | 11.0 | 5.1 µs | 2167 µs |
| 12 | 512 KiB | 16K | 4.29 | 6.00 | 10.2 | 3.8 µs | 682 µs |

- Latency is flat at ~3.6-3.8 ms for 6 misses (~12 GB/s; the SSD ceiling for this size is ~14-15 GB/s). Threads,
  chunk size and alignment don't change latency within noise. They do change **CPU**: 16 KiB-aligned 1 MiB chunks
  on 8 threads cost 339 µs per 7 MB miss, the same as a bare pread (~46 µs/MB, separate probe). Exact
  (unaligned) ranges cost 1.4-1.7x more CPU, and whole-matrix preads more again. Current defaults: **8 threads, 384 KiB
  chunks, 16 KiB alignment** (reduced from 1 MiB for Two-Phase `GU-first` overlap; see §3).
- ensure() call time (lock + policy + request build + submit) went from 35-86 µs to 3.5-6 µs once the submit woke
  one worker instead of all 16 (chain wake-up: each woken worker wakes the next while work remains).
- 16 concurrent clients, 1 miss each (16 pool threads): 160 experts, 1.21 GB in 86.6 ms = **13.9 GB/s**; per-ensure
  p50 8.6 ms, p99 9.3 ms (queueing behind the 15 other clients).
- Bulk stream, 48 cold experts of one layer through the ring, CPU consumer: ring 8: **13.05 GB/s**; ring 16:
  12.2 GB/s (0.33 GB in 26-27 ms). One full layer (384 experts, 2.65-3.5 GB) would take ~0.2-0.27 s, i.e. ~9 s per
  prefill-chunk pass over all 40 layers when nothing is cached.
- Decode cost model: a token with m expert misses waits ~ m x 7.3 MB / 12 GB/s ≈ 0.6 ms per miss (when issued
  together per layer).

**Policy simulation (`bench_experts_io sim`, dry_io, real geometry, 40 GiB arena = 5640 slots, synthetic Zipf routing,
second half of a 4000-token trace measured after warming on the first half; static stats = first half):**

| routing | LRU | LFU exact | LFU sampled 64 | Static (85% pinned) |
|---|---|---|---|---|
| Zipf s=0.6 hit / miss GB per token | 52.7% / 0.852 | 58.2% / 0.752 | 58.2% / 0.753 | **62.3% / 0.686** |
| Zipf s=1.0 hit / miss GB per token | 75.8% / 0.436 | 79.0% / 0.377 | 79.0% / 0.378 | **81.9% / 0.329** |
| ensure(6) bookkeeping | 0.3-0.5 µs | 3.9-7.6 µs | 0.5-0.9 µs | 0.24-0.42 µs |

Synthetic routing, so only the ranking is meaningful. Frequency beats recency, and sampled LFU loses nothing
against exact LFU. Real routing statistics from the model decide the final policy.

**Engram rows (`bench_engram_io`, uniformly random cold rows, row cache off):**

Decode, 48 rows per token (100 tokens per config):

| mode | QD 8 p50 / p99 | QD 16 p50 / p99 | QD 32 p50 / p99 |
|---|---|---|---|
| exact 144 B | 0.531 / 0.590 ms | 0.371 / 0.422 | **0.322 / 0.409** |
| 4 KiB block | 0.472 / 0.532 | 0.343 / 0.418 | 0.316 / 0.432 |
| 16 KiB page | 0.591 / 2.945 | 0.376 / 4.496 | 0.329 / 0.391 |

Prompt batch, 256 tokens = 12288 rows in one async request:

| mode | QD 16 | QD 32 | QD 64 | bytes read |
|---|---|---|---|---|
| exact | 69.5 ms (177K rows/s) | 57.9 ms (212K) | **51.8 ms (237K rows/s)** | 1.8 MB |
| 4 KiB | 63.5 ms (194K) | 56.9 ms (216K) | 52.1 ms (236K) | 51.9 MB |
| 16 KiB | 69.8 ms (176K) | 58.4 ms (210K) | 52.9 ms (232K) | 202.7 MB |

- Decode target (< 1 ms) met with margin: **0.32 ms p50 / 0.41 ms p99 at QD 32**. Default: exact mode, 32
  threads. Small reads are IOPS-bound: ~210K IOPS at QD 32 and ~235K at QD 64, for 144 B and 16 KiB reads alike (more
  than the ~95K in SPEC §1, which came from a different probe). Exact 144 B reads move 100x fewer bytes than 16 KiB
  pages at the same latency, so exact is the default.
- Long prompts: 48 rows/token at ~237K rows/s ≈ **0.2 ms/token, about 40 s for a 200K-token prompt** before dedupe.
  This has to overlap with prefill compute: issue chunk k+1's rows while chunk k runs. Try QD 128 next.

## 8. Limits / caveats

- Expert data is served in GGUF block layout. A repacked expert layout would need a repack-on-load hook in
  `load_locked` (CPU cost per miss) or a pre-repacked expert file on SSD.
- `stream()` uses one global ring: streams are consumed in creation order (fine for layer-sequential prefill). Every ring
  item must be consumed, or later streams stall.
- `ensure()` blocks if a class has no evictable slot. Size the arena so concurrent leases (<= 6 per layer x layers in
  flight) are a small fraction of each class.
- dry_io mode (policy simulation) allocates nothing. Its numbers in §7 use a synthetic Zipf routing trace; real
  routing statistics must come from the model (`write_routing_stats`).
- The F_NOCACHE fds still serve pages already in the unified page cache (e.g. after an mmap-based oracle run), so cold
  numbers need the mincore filter used by the benches.

- **Production defaults (`from_env()`):** `MACSEEK_POLICY=lfu` (or `static` when `MACSEEK_ROUTING_STATS` is set),
  `MACSEEK_PF_COLD=1`, `MACSEEK_CLASS_SLACK_PCT=9.0` (coalesces 1214's 8 quant combos into 3 balanced pools so 1-layer
  classes never starve), `MACSEEK_PF_PIN_FREE_PER_LAYER=30` (`pin_resident_per_layer` scales unpinned slots by layers
  per class), and `MACSEEK_PF_LEAD=256` (late next-layer prefill prefetch at the final MoE group, cutting wasted
  prefetches −77% and prefill SSD I/O from 147 → 102 GB/chunk on 1214).
- **Gotcha (measured):** queue-level `MTLResidencySet` over 32+ GiB of `newBufferWithBytesNoCopy` allocations adds
  ~11 ms per compute-encoder boundary on macOS/Metal 4 (25× decode slowdown). It is gated off by default
  (`MACSEEK_RESIDENCY_SET=0`).

## 9. Next ideas

1. Feed real routing traces (from the oracle or engine) into `bench_experts_io sim` style replay to pick the policy
   and `pin_fraction`; Static + LFU-tail is likely best.
2. Prefill stream -> cache admission: insert streamed experts into evictable slots when the policy rates them above the
   current victim (no extra reads).
3. Expert-major file layout (a one-time rewrite of the 107 GiB of experts so each slot is one contiguous read)
   would turn 3 reads/miss into 1 and allow > 1 MiB sequential runs. Measure first: the chunked reads already reach
   12 GB/s.
