# Environment Variables Reference

MacSeek reads `MACSEEK_*` environment variables through the helpers in `src/core/env.hpp` (`env_int`, `env_bool`, `env_f`, `env_str`) and a small number of direct `getenv()` lookups.

- **Boolean flags**: parsed as integers (`0` = off, non-zero integer = on; unset or empty string uses the default). `MACSEEK_VERBOSE` uses `env_bool()` consistently across `src/model/ds41.mm` (default `true`), `src/app/main.cpp` (default `false`), and `src/store/experts.mm` (default `false`), so `MACSEEK_VERBOSE=0` disables verbose logs everywhere and `MACSEEK_VERBOSE=1` enables them everywhere.
- **Scope**: this document covers all **244** runtime `MACSEEK_*` variables read under `src/` plus **2** test-only variables read in `tests/`, organized into three tiers:
  1. [Tier 1: User-facing runtime variables](#tier-1-user-facing-runtime-variables)
  2. [Tier 2: Advanced tuning variables](#tier-2-advanced-tuning-variables)
  3. [Tier 3: Internal debug, profiling, and test variables](#tier-3-internal-debug-profiling-and-test-variables)

---

## Tier 1: User-facing runtime variables

Everyday configuration for model discovery, vision/Engram GGUFs, speculative decoding, HTTP server auth/CORS, logging, context length, and vision input limits.

### Model, projector, Engram, and shader paths

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_MODEL` | `""` (auto-discover) | `src/core/cli.cpp`, `src/gguf/gguf.cpp`, `src/model/ds41.mm`, `src/tok/tokenizer.cpp` | Direct path to model split 1 GGUF (highest priority). |
| `MACSEEK_MODEL_DIR` | `""` (HF cache / `~/.omlx/models`) | `src/core/model_path.hpp` | Directory containing split `.gguf` files (auto-finds `*-00001-of-*.gguf`, `mmproj*.gguf`, and standalone Engram GGUFs). |
| `MACSEEK_GGUF` | `""` (falls back to `MACSEEK_MODEL`) | `src/tok/tokenizer.cpp` | Tokenizer GGUF override for CLI tokenizer commands (`tokenize`, `detok`, `chat-format`). |
| `MACSEEK_MMPROJ` | `""` (auto-discover) | `src/core/cli.cpp`, `src/core/model_path.hpp`, `src/model/ds41.mm` | Vision projector GGUF path (also set by `--mmproj`). Set to `none`, `0`, `off`, or `false` to disable vision. |
| `MACSEEK_ENGRAM` | `""` (auto-discover) | `src/core/cli.cpp`, `src/core/model_path.hpp`, `src/model/ds41.mm` | Standalone Engram table GGUF path (also set by `--engram`). Takes precedence over `MACSEEK_ENGRAM_GGUF`. |
| `MACSEEK_ENGRAM_GGUF` | `""` (auto-discover) | `src/core/model_path.hpp`, `src/model/ds41.mm` | Fallback alias for `MACSEEK_ENGRAM` when specifying a standalone Engram GGUF. |
| `MACSEEK_METALLIB` | Build-time `build/macseek.metallib` (when `xcrun metal` and `xcrun metallib` exist; otherwise `build/macseek.metal`) | `src/core/metal.mm` | Path to a precompiled `.metallib` or bundled `.metal` shader source file. |
| `MACSEEK_PRECOMPILED_METALLIB` | `1` | `src/core/metal.mm` | Use precompiled `build/macseek.metallib` when available (`0` forces bundled `build/macseek.metal` runtime source compilation). |
| `MACSEEK_SHADER_CACHE` | `1` (`~/.cache/macseek`) | `src/core/metal.mm` | Persistent `MTLBinaryArchive` pipeline cache: `0` disables, `1` uses default directory, any other non-empty string sets the cache directory. |

### Core runtime behavior

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_SPEC` | `8` (clamped `0..8`) | `src/app/model_backend.mm`, `src/app/model_cmds.mm`, `src/core/cli.cpp` | Speculative decoding verify batch size (`0` disables speculation; `8` = up to 7 draft tokens verified per step). |
| `MACSEEK_SPEC_ADAPT` | `0` (opt-in) | `src/model/spec_gate.cpp`, `src/app/model_backend.mm` | Per-request adaptive speculative gating: measure a `K=1` decode baseline during warm-up, then disable speculation for the rest of the request when the rolling window of recent spec verify steps (last 8, >=6 samples) is >20% slower in ms/token (`0` = default legacy unconditional spec; `1` = enable gating). |
| `MACSEEK_SPEC_ADAPT_WARM` | `2` | `src/model/spec_gate.cpp`, `src/app/model_backend.mm` | Number of timed `K=1` baseline samples collected after the cold first decode step when `MACSEEK_SPEC_ADAPT=1` (`0..8`; `0` disables adaptive gating entirely). |
| `MACSEEK_VERBOSE` | `1` (`ds41.mm`) / `0` (`main.cpp`, `experts.mm`) | `src/app/main.cpp`, `src/model/ds41.mm`, `src/store/experts.mm` | Unified diagnostic logging switch (`0` disables everywhere, `1` enables everywhere; unset defaults to on for model load/stats and off for CLI tokenizer load and expert cache pinning). |
| `MACSEEK_MAX_POS` | `262144` | `src/kernels/attn.mm` | Maximum sequence length supported for RoPE tables and compressed KV caches. |
| `MACSEEK_CHUNK` | `4096` | `src/model/ds41.mm` | Maximum prefill chunk size in tokens. |
| `MACSEEK_ARENA_GB` | `0` (auto via memguard) | `src/model/ds41.mm`, `src/store/experts.mm`, `src/store/memguard.cpp` | Explicit expert cache arena size in GiB (`0` = auto-size within GPU budget and cap). |
| `MACSEEK_SNAP_PIECE` | `32768` | `src/app/model_cmds.mm` | Prefill piece size in tokens when building state snapshots via `macseek snapshot`. |
| `MACSEEK_PREFIX_CACHE` | `1` | `src/app/model_backend.mm` | Enable the disk-backed conversation prefix snapshot cache for text-only requests (`0` = disable). Snapshots are saved at the chat-template cut point of each request and restored when a later prompt extends the saved prefix. Snapshots are bound to the model config, GGUF weight files, and tokenizer identity; corrupt, oversized, or symlinked files are rejected. |
| `MACSEEK_PREFIX_CACHE_DIR` | `$HOME/Library/Caches/MacSeek/prefix` | `src/app/model_backend.mm`, `src/server/prefix_cache.cpp` | Private (`0700`) directory holding prefix snapshot `.state`/`.ids` file pairs. If unset and `HOME` is unset, the prefix cache is disabled with a warning. |
| `MACSEEK_PREFIX_CACHE_MAX_MB` | `1024` | `src/app/model_backend.mm` | On-disk budget for prefix snapshots in MiB; least recently used snapshots are removed first. |
| `MACSEEK_PREFIX_CACHE_MAX_ENTRIES` | `6` | `src/app/model_backend.mm` | Maximum number of prefix snapshots kept on disk. |

### Vision request limits

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_VISION_MAX_IMAGES` | `16` (min `1`) | `src/model/vision.mm` | Maximum number of image blocks allowed per request. |
| `MACSEEK_VISION_MAX_EDGE` | `16384` (min `64`) | `src/model/vision.mm` | Maximum image width or height in pixels. |
| `MACSEEK_VISION_MAX_IMAGE_PIXELS` | `36000000` (min `4096`) | `src/model/vision.mm` | Maximum decoded pixels per single image (~36 MP). |
| `MACSEEK_VISION_MAX_REQUEST_PIXELS` | `72000000` (min `4096`) | `src/model/vision.mm` | Maximum cumulative decoded pixels across all images in one request. |
| `MACSEEK_VISION_MAX_IMAGE_BYTES` | `33554432` (32 MiB, min `4096`) | `src/model/vision.mm` | Maximum compressed input size in bytes per image. |

### HTTP server

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_API_KEY` | `""` (auth disabled) | `src/app/main.cpp` | Bearer API key required on `macseek serve` API routes (`Authorization: Bearer <KEY>`; overridden by `--api-key`). |
| `MACSEEK_CORS_ORIGINS` | `""` (CORS disabled) | `src/app/main.cpp` | Comma-separated CORS origin allowlist for `macseek serve` (overridden by `--cors-origin`). |
| `MACSEEK_ALLOWED_HOSTS` | `""` (loopback / bound host only) | `src/app/main.cpp` | Comma-separated extra allowed `Host` header values (`host` or `host:port`) for `macseek serve` DNS-rebinding protection (overridden by `--allowed-hosts`). |

---

## Tier 2: Advanced tuning variables

Performance, memory layout, scheduling, and kernel launch-shape knobs. Changing these is intended for contributors benchmarking or tuning specific hardware/quantizations; keep defaults for normal use.

### Memory budget, weights, expert cache, and SSD I/O

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_AUTO_ARENA` | `0` | `src/store/memguard.cpp`, `src/model/ds41.mm` | Opt-in portable startup expert arena sizing from host `MemStatus`, Metal `recommendedMaxWorkingSetSize`, and model working set (`0` = default legacy `45.5` GiB cap / `60.0` GiB GPU budget; `1` = auto sizing; untested end-to-end on 96/128/192 GB Macs). |
| `MACSEEK_GPU_MARGIN_GB` | `1.0` | `src/store/memguard.cpp`, `src/model/ds41.mm` | Metal runtime buffer margin in GiB subtracted from `recommendedMaxWorkingSetSize` when `MACSEEK_AUTO_ARENA=1`. |
| `MACSEEK_GPU_BUDGET_GB` | `60.0` (`0.0` when `MACSEEK_AUTO_ARENA=1`) | `src/store/memguard.cpp`, `src/model/ds41.mm` | Unified GPU memory budget ceiling in GiB used by arena sizing (`0.0` derives budget from `recommendedMaxWorkingSetSize` minus `MACSEEK_GPU_MARGIN_GB` when `MACSEEK_AUTO_ARENA=1`). |
| `MACSEEK_ARENA_CAP_GB` | `45.5` (`0.0` when `MACSEEK_AUTO_ARENA=1`) | `src/store/memguard.cpp`, `src/model/ds41.mm` | Upper cap in GiB on auto-sized expert arena allocation (`0.0` = uncapped beyond model working set when `MACSEEK_AUTO_ARENA=1`). |
| `MACSEEK_HEADROOM_GB` | `3.0` | `src/store/memguard.cpp`, `src/model/ds41.mm` | Host/OS memory headroom in GiB reserved by `recommend_arena_bytes`. |
| `MACSEEK_PLANNED_GB` | `2.0` | `src/store/memguard.cpp`, `src/model/ds41.mm` | Planned transient/scratch memory allowance in GiB for arena sizing. |
| `MACSEEK_ARENA_REMAINDER` | `1` | `src/store/experts.mm`, `src/store/experts.hpp` | Distribute `arena_bytes % per_layer_bytes` remainder slots across size classes when routing stats are absent (`0` = legacy floor division). |
| `MACSEEK_SETTLE_ADAPTIVE` | `1` | `src/model/ds41.mm` | Use adaptive startup memory-settle polling instead of the legacy fixed 250 ms loop when host RAM clamps the arena (`1` = enabled, `0` = legacy fixed polling). |
| `MACSEEK_PARALLEL_ROUTER_INIT` | `1` | `src/model/ds41.mm` | Parallelize startup router BF16 validation/packing and predictor router quantization across layers (`0` = sequential). |
| `MACSEEK_FUSED_ROUTER_INIT` | `1` | `src/model/ds41.mm` | Fuse startup router F32→BF16 validation/packing with predictor (`Q4_0`/`Q8_0`) quantization in a single pass (`0` = separate passes). |
| `MACSEEK_ARENA_PREFAULT` | `1` | `src/store/experts.mm` | Prefault anonymous expert arena pages at allocation time. |
| `MACSEEK_ARENA_PREFAULT_ASYNC` | `0` | `src/store/experts.mm`, `src/core/startup.cpp` | Opt-in async tail prefault: prefault only a bounded low-index prefix synchronously and fault remaining untouched free slots in background workers when `MACSEEK_ARENA_PREFAULT=1` and `MACSEEK_ARENA_MLOCK=0` (`0` = default legacy synchronous full-arena prefault; `1` = enable async tail prefault). |
| `MACSEEK_ARENA_PREFAULT_SYNC_MB` | `512` | `src/store/experts.mm`, `src/core/startup.cpp` | Synchronous prefix prefault byte budget in MiB across size classes (subject to a 12-slot per-class floor) when `MACSEEK_ARENA_PREFAULT_ASYNC=1`. |
| `MACSEEK_ARENA_PREFAULT_THREADS` | `2` | `src/store/experts.mm`, `src/core/startup.cpp` | Number of low-priority background prefault worker threads (clamped to `1..8`) when `MACSEEK_ARENA_PREFAULT_ASYNC=1`. |
| `MACSEEK_ARENA_MLOCK` | `0` | `src/store/experts.mm` | Wire (`mlock`) the expert arena pages (`1` = on). |
| `MACSEEK_CLASS_SLACK_PCT` | `9.0` | `src/store/experts.mm` | Per-size-class slot allocation slack percentage. |
| `MACSEEK_POLICY` | `"lfu"` (or `"static"` if `MACSEEK_ROUTING_STATS` set) | `src/store/experts.mm` | Expert cache eviction policy: `lfu`, `lru`, or `static`. |
| `MACSEEK_ROUTING_STATS` | `""` | `src/store/experts.mm` | Path to routing statistics file used by the `static` policy and class sizing. |
| `MACSEEK_LFU_SAMPLE` | `64` | `src/store/experts.mm` | Random candidate sample count for LFU victim selection (`0` = exact scan). |
| `MACSEEK_LFU_DECAY` | `0.5` | `src/store/experts.mm` | Aging multiplier applied to LFU counts every `MACSEEK_LFU_PERIOD` demand accesses. |
| `MACSEEK_LFU_PERIOD` | `262144` | `src/store/experts.mm` | Number of demand accesses between LFU aging passes. |
| `MACSEEK_LFU_COST_ALPHA` | `0.0` | `src/model/ds41.mm` | Stall-weighted per-layer LFU cost weight (`0.0` = uniform). |
| `MACSEEK_IO_THREADS` | `8` | `src/store/experts.mm` | Number of `pread` worker threads in the expert `IoPool`. |
| `MACSEEK_READ_CHUNK_KB` | `384` | `src/store/experts.mm` | Split size in KiB for each expert matrix SSD read (`0` = one `pread` per matrix). |
| `MACSEEK_IO_ALIGN` | `16384` | `src/store/experts.mm` | Byte alignment for SSD read ranges (power of 2 `<= 16384`, `1` = exact). |
| `MACSEEK_IO_BOUNCE` | `0` | `src/store/io_pool.cpp` | Read into a bounce buffer before copying to the GPU slot (`1` = enabled). |
| `MACSEEK_IO_PF_GU2` | `0` | `src/store/io_pool.cpp` | Enable two-phase gate+up I/O splitting during prefill reads (`1` = enabled). |
| `MACSEEK_IOPOOL_BATCH_SCOPE` | `0` | `src/store/io_pool.cpp` | Restrict demand-queue gate+up-first chunk reordering in `IoPool` to requests sharing the head request's `batch_id` (`0` = legacy cross-batch global lookahead, `1` = opt-in batch-scoped). |
| `MACSEEK_PF_COLD` | `1` | `src/store/experts.mm` | Insert prefetched experts as cold candidates so unused prefetches evict first. |
| `MACSEEK_PF_QDEPTH_CAP` | `0` (uncapped; `4` when `MACSEEK_PF_SLOT_AUTO=1` on large slots) | `src/store/prefetch_policy.hpp` | Maximum in-flight speculative prefetch queue depth (`0` = no cap). |
| `MACSEEK_PF_BULK_QDEPTH_CAP` | `0` (uncapped) | `src/store/prefetch_policy.hpp` | Maximum in-flight bulk prefill lookahead queue depth (`0` = bypass decode `qdepth_cap`). |
| `MACSEEK_PF_SLOT_AUTO` | `0` | `src/store/prefetch_policy.hpp` | Opt-in slot-size-aware decode/verify prefetch caps when slot size exceeds `MACSEEK_PF_LARGE_SLOT_MB` (`0` = legacy defaults; `1` = enable; model-level MXFP4-T4/IQ1_S benchmarks pending). |
| `MACSEEK_PF_COUNT_INFLIGHT` | `0` | `src/store/prefetch_policy.hpp`, `src/store/experts.mm` | Opt-in tracking of both queued and active worker-executing prefetch requests against `qdepth_cap` (`0` = queued-only legacy count; `1` = include active in-flight requests). |
| `MACSEEK_PF_LARGE_SLOT_MB` | `12.0` | `src/store/prefetch_policy.hpp` | Expert slot size threshold in MiB above which `MACSEEK_PF_SLOT_AUTO=1` enables large-slot prefetch caps. |
| `MACSEEK_EMBD_RESIDENT` | `0` | `src/store/weights.cpp` | Keep `token_embd.weight` resident on GPU (`0` = `pread` on demand). |
| `MACSEEK_WEIGHTS_THREADS` | `8` | `src/store/weights.cpp` | Parallel `pread` threads for loading resident dense weights. |
| `MACSEEK_WEIGHTS_MLOCK` | `1` | `src/store/weights.cpp` | Wire (`mlock`) resident dense weight arena before reading. |
| `MACSEEK_WEIGHTS_PREFAULT` | `0` | `src/store/weights.cpp` | Touch resident dense weight arena pages before reading (when `!mlock`). |
| `MACSEEK_RESIDENCY_SET` | `0` | `src/core/metal.mm` | Attach an `MTLResidencySet` to the Metal command queue (`1` = enabled). |
| `MACSEEK_SCRATCH_ALIAS` | `1` | `src/model/ds41.mm` | Alias prefill activation and scratch buffers inside the unified `pf_ws` workspace. |
| `MACSEEK_LAZY_EKV` | `1` | `src/model/ds41.mm` | Lazily allocate prefill Engram KV buffers on first prefill. |

### Engram streaming and caching

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_ENGRAM_THREADS` | `32` | `src/store/engram.cpp` | `IoPool` worker thread count / queue depth for Engram row fetches. |
| `MACSEEK_ENGRAM_MODE` | `"exact"` | `src/store/engram.cpp` | Engram SSD read granularity: `exact` (exact row byte length, format-dependent), `4k`, or `16k`. |
| `MACSEEK_ENGRAM_CACHE_MB` | `-1` (uses struct default `512` MiB) | `src/store/engram.cpp` | Engram RAM row cache size in MiB (`0` disables cache). |
| `MACSEEK_ENGRAM_CACHE_OPT` | `1` | `src/store/engram.cpp`, `src/store/engram.hpp` | Use exact set counts and fast range reduction in the Engram RAM row cache (`0` = legacy power-of-2 modulo indexing). |
| `MACSEEK_ENGRAM_AHEAD` | `1` | `src/model/ds41.mm` | Overlap next-chunk Engram row prefetch during chunked prefill. |
| `MACSEEK_ENGRAM_SPLIT_SYNC` | `0` | `src/model/ds41.mm` | Split Engram row-fetch synchronization independently per Engram layer (`1` = per-layer sync; `0` = combined wait). |

### Activation quantization and router precision

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_ACTQ` | `0` | `src/kernels/attn.mm`, `src/model/dec_layer.mm`, `src/model/ds41.mm` | Enable fp8/fp4 activation-quantization simulation in attention (`0` matches llama.cpp oracle best). |
| `MACSEEK_ACTQ_OUT` | `MACSEEK_ACTQ` (`0`) | `src/model/dec_layer.mm`, `src/model/ds41.mm` | Enable fp8 simulation of attention output before `wo_a` (inherits `MACSEEK_ACTQ` when unset). |
| `MACSEEK_ROUTER_BF16` | `1` | `src/model/dec_layer.mm`, `src/model/ds41.mm` | Use exact BF16 router weights instead of F32 (`0` = F32). |

### Decode schedule, fusion, and synchronization

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_DEC_LAYER` | `1` | `src/model/ds41.mm` | Use the modular decode layer encoder (`dec_layer.mm`). |
| `MACSEEK_DEC_TABLE` | `1` | `src/model/ds41.mm` | Use device-address pointer table mode for routed MoE experts in decode. |
| `MACSEEK_DEC_SYNC` | `"shared"` | `src/model/ds41.mm` | CPU/GPU decode handshake mode: `"shared"` / `"2"`, `"sgu"` / `"1"`, or `"0"` (per-layer commit). |
| `MACSEEK_DEC_2CB` | `1` | `src/model/ds41.mm` | Split non-pre-encoded decode into 2 progressive command buffers to hide encode latency. |
| `MACSEEK_DEC_PRE_ENCODE` | `1` | `src/model/ds41.mm` | Pre-encode next token's decode command buffer during the current token's head GPU tail. |
| `MACSEEK_DEC_TWOPHASE` | `1` | `src/model/ds41.mm` | Two-phase `GU-first` MoE expert streaming in decode (start gate+up before down finishes reading). |
| `MACSEEK_DEC_ENGRAM_OVERLAP` | `1` | `src/model/ds41.mm` | Overlap Engram row fetch with layer 0 execution during decode. |
| `MACSEEK_DEC_LATE_PF` | `1` (`0` when `MACSEEK_PF_SLOT_AUTO=1` on large slots) | `src/store/prefetch_policy.hpp` | Issue late next-layer prefetches after demand hits in decode. |
| `MACSEEK_DEC_PIPE` | `0` | `src/model/ds41.mm` | Enable pipelined decode execution path (`1` = enabled). |
| `MACSEEK_LEASE_RELEASE_EARLY` | `1` | `src/model/ds41.mm` | Release decode/verify expert cache leases as soon as the next layer begins (`0` = hold all layer leases until step end). |
| `MACSEEK_GPU_SAMPLING` | `1` | `src/app/model_backend.mm` | Use GPU-side sampling (`argmax`, Gumbel, top-k) instead of copying full logits to CPU (`0` = CPU logits path). |
| `MACSEEK_CPU_WAIT_IO` | `0` | `src/model/ds41.mm` | Wait on CPU for decode expert I/O instead of GPU `MTLSharedEvent` (`1` = CPU wait). |
| `MACSEEK_TBL_STRIDE` | `1024` | `src/model/ds41.mm` | Byte stride between per-layer entries in the decode expert pointer table buffer. |
| `MACSEEK_DEC_FUSE` | `0` | `src/model/dec_layer.mm` | Enable experimental decode fusion defaults (`sgu_router` and `engram_bg`). |
| `MACSEEK_DEC_REORDER` | `1` | `src/model/dec_layer.mm` | Reorder independent decode attention/HC dispatches to reduce barriers. |
| `MACSEEK_DEC_NORMQB` | `0` | `src/model/dec_layer.mm` | Fuse RMSNorm into `q_b` matvec during decode (`1` = enabled). |
| `MACSEEK_DEC_COMBINE` | `1` | `src/model/dec_layer.mm`, `src/model/ds41.mm` | Use fused sparse-attention combine kernel in decode and speculative verify (`0` = split-combine fallback). |
| `MACSEEK_DEC_SGU_ROUTER` | `0` (`1` if `MACSEEK_DEC_FUSE=1`) | `src/model/dec_layer.mm` | Overlap shared gate+up with router launch (`0`/`1`). |
| `MACSEEK_DEC_ENGRAM_BG` | `0` (`2` if `MACSEEK_DEC_FUSE=1`) | `src/model/dec_layer.mm` | Background Engram preparation mode in decode (`0` = off, `1`/`2` = overlapped). |
| `MACSEEK_DEC_HC_SPLIT` | `2` | `src/model/dec_layer.mm` | Row split factor for decode hyper-connection kernels. |
| `MACSEEK_DEC_MOE_GU_NR` | `0` (auto) | `src/model/dec_layer.mm` | Decode table-MoE gate+up rows per thread override (`0` = default). |
| `MACSEEK_DEC_MOE_GU_RSG` | `0` (auto) | `src/model/dec_layer.mm` | Decode table-MoE gate+up simdgroups per threadgroup override (`0` = default). |
| `MACSEEK_DEC_MOE_D_NR` | `0` (auto) | `src/model/dec_layer.mm` | Decode table-MoE down rows per thread override (`0` = default). |
| `MACSEEK_DEC_MOE_D_RSG` | `0` (auto) | `src/model/dec_layer.mm` | Decode table-MoE down simdgroups per threadgroup override (`0` = default). |

### Expert predictor and decode prefetch

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_PRED` | `1` | `src/model/dec_layer.mm`, `src/model/ds41.mm` | Enable next-layer expert router predictor and speculative prefetch in decode. |
| `MACSEEK_PRED_DEPTH` | `1` (max `4`) | `src/model/dec_layer.mm`, `src/model/ds41.mm` | Number of future layers predicted ahead (`1..4`). |
| `MACSEEK_PRED_K` | `8` (`6` when `MACSEEK_PF_SLOT_AUTO=1` on large slots) | `src/store/prefetch_policy.hpp` | Number of top predicted experts prefetched per lookahead layer `d = 1`. |
| `MACSEEK_PRED_K2` | `0` (use `MACSEEK_PRED_K`) | `src/model/ds41.mm` | Optional smaller prefetch count `K` for lookahead layers `d >= 2`. |
| `MACSEEK_PRED_K_MIN` | `0` | `src/model/ds41.mm` | Minimum adaptive prefetch count when `MACSEEK_PRED_ADAPT_THRESH > 0`. |
| `MACSEEK_PRED_K_MAX` | `8` | `src/model/ds41.mm` | Maximum adaptive prefetch count (clamped to `kPredTrackMax`). |
| `MACSEEK_PRED_ADAPT_THRESH` | `0.0` (disabled) | `src/model/ds41.mm` | Hit-rate threshold for adaptive per-layer prefetch `K` scaling. |
| `MACSEEK_PRED_MARGIN` | `-1.0` (disabled) | `src/model/ds41.mm` | Logit margin cutoff for filtering low-confidence predicted experts. |
| `MACSEEK_PRED_MAX_MISS` | `0` (unlimited; `2` when `MACSEEK_PF_SLOT_AUTO=1` on large slots) | `src/store/prefetch_policy.hpp` | Cap on predicted SSD misses issued per layer (`0` = uncapped). |
| `MACSEEK_PRED_BIAS_ALPHA` | `0.15` | `src/model/ds41.mm` | EMA smoothing factor for per-layer predictor bias correction (`0.0` disables). |
| `MACSEEK_PRED_Q4` | `1` | `src/model/ds41.mm` | Store predictor router weights in `Q4_0` instead of `Q8_0`. |
| `MACSEEK_PRED_Q8` | `1` | `src/model/dec_layer.mm`, `src/model/ds41.mm` | Use quantized (`Q4_0`/`Q8_0`) predictor router weights (`0` = F32 router). |
| `MACSEEK_L0_PRED` | `1` | `src/model/ds41.mm` | Enable token-ID memoized layer-0 expert prediction. |

### Prefill schedule, pinning, and overlap

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_MOE_GROUP` | `64` | `src/model/ds41.mm` | Number of routed experts processed per prefill MoE group. |
| `MACSEEK_MOE_GROUP_SMALL` | `0` (disabled) | `src/model/ds41.mm` | Routed experts per prefill MoE group for short chunks (`n <= MACSEEK_MOE_GROUP_SMALL_MAX`); `0` uses `MACSEEK_MOE_GROUP`. |
| `MACSEEK_MOE_GROUP_SMALL_MAX` | `0` | `src/model/ds41.mm` | Maximum prefill chunk token count for `MACSEEK_MOE_GROUP_SMALL`. |
| `MACSEEK_MATVEC_N_MAX` | `16` | `src/model/ds41.mm` | Maximum batch size `n` using the small-`n` `matvec_n` path instead of GEMM. |
| `MACSEEK_PF_X16` | `1` | `src/model/ds41.mm` | Convert `P.x`/`P.qrn` to F16 once per prefill layer for reuse across projections. |
| `MACSEEK_PF_FUSE` | `1` | `src/model/prefill_fuse.hpp`, `src/model/ds41.mm` | Master switch for prefill (`n > mvn_max`) DRAM-reduction fusions (`wo_a` strided F16, HC/RMSNorm F16, shared router F16, MoE group-0 overwrite; `0` = rollback). |
| `MACSEEK_PF_FUSE_WOA` | `MACSEEK_PF_FUSE` (`1`) | `src/model/prefill_fuse.hpp`, `src/model/ds41.mm` | Write `wo_a` directly to strided F16 `oa_use`, skipping `P.otmp`, `m_ungroup`, and `L.o_b` F32→F16 conversion. |
| `MACSEEK_PF_FUSE_HC_NORM` | `MACSEEK_PF_FUSE` (`1`) | `src/model/prefill_fuse.hpp`, `src/model/ds41.mm` | Emit F16 directly from `arch_hc_post_pre_n` and `q_a_norm` (`arch_rmsnorm`), skipping separate `encode_f32_to_f16` dispatches. |
| `MACSEEK_PF_FUSE_ROUTER` | `MACSEEK_PF_FUSE` (`1`) | `src/model/prefill_fuse.hpp`, `src/model/ds41.mm` | Convert `P.x` to F16 once per layer and share across `L.gate_inp` and `P.L[l+1].gate_inp` when `MACSEEK_PF_PRED=1`. |
| `MACSEEK_PF_FUSE_MOE_OVERWRITE` | `MACSEEK_PF_FUSE` (`1`) | `src/model/prefill_fuse.hpp`, `src/model/ds41.mm` | Pass `overwrite=1` to `q_moe_reduce` on MoE group 0 and skip `fill(E, P.sub)`. |
| `MACSEEK_PF_FUSE_ATTN_F16` | `0` | `src/model/prefill_fuse.hpp`, `src/model/ds41.mm`, `src/kernels/attn.mm` | Emit F16 directly from `attn_pf2_pv_f16` / `attn_pf2_pv_packed_f16` into `P.aout` for `wo_a` on folded chunked prefill, skipping `q::encode_f32_to_f16` and its barrier (opt-in pending Apple Silicon Metal verification). |
| `MACSEEK_PF_FUSE_FFN_F16` | `0` | `src/model/prefill_fuse.hpp`, `src/model/ds41.mm`, `src/kernels/quant.mm` | Emit F16 directly from `hc_ffn` (`arch_hc_post_pre_n_f16`) into `P.x` for the prefill router and `q_moe_gather_f16`, skipping `q::encode_f32_to_f16` and its barrier (opt-in pending Apple Silicon Metal verification). |
| `MACSEEK_PF_OVERLAP` | `1` | `src/model/ds41.mm` | Overlap layer `l`'s tail MoE group with layer `l+1`'s attention via `MTLEvent` (`pchain`). |
| `MACSEEK_PF_CANCEL` | `1` | `src/model/ds41.mm` | Cancel stale pending prefetches when moving to the next layer. |
| `MACSEEK_PF_GPU_WAIT` | `0` (CPU waits) | `src/model/ds41.mm` | Use GPU `MTLSharedEvent` waits for prefill expert I/O (`0` = CPU waits before commit). |
| `MACSEEK_PF_CACHED_FIRST` | `0` | `src/model/ds41.mm` | Process already-cached experts before streaming misses in prefill MoE groups. |
| `MACSEEK_PF_WEIGHTED_LFU` | `1` | `src/model/ds41.mm` | Weight prefill LFU frequency updates by per-expert token routing count. |
| `MACSEEK_PF_PREFETCH` | `1` | `src/model/ds41.mm` | Enable asynchronous prefetching of upcoming prefill MoE expert groups. |
| `MACSEEK_PF_PREFETCH_MIN` | `1024` | `src/model/ds41.mm` | Minimum prefill chunk token count required to enable group prefetching. |
| `MACSEEK_PF_LEAD` | `256` | `src/model/ds41.mm` | Number of experts prefetched ahead during chunked prefill. |
| `MACSEEK_PF_LEAD_EARLY` | `0` | `src/model/ds41.mm` | Start prefill lead prefetch earlier in the layer pipeline (`1` = enabled). |
| `MACSEEK_PF_PRED` | `0` | `src/model/ds41.mm` | Use router prediction for small-chunk prefill prefetching (`1` = enabled). |
| `MACSEEK_PF_PRED_K` | `8` | `src/model/ds41.mm` | Number of predicted experts prefetched when `MACSEEK_PF_PRED=1`. |
| `MACSEEK_PF_PRED_MAX_N` | `0` (unlimited) | `src/model/ds41.mm` | Limit predicted prefill prefetching to chunks of at most this many tokens (`0` = all chunks). |
| `MACSEEK_PF_PIN` | `1` | `src/model/ds41.mm` | Pin hot resident experts during prefill to prevent scan-induced cache thrashing. |
| `MACSEEK_PF_PIN_BALANCED` | `1` | `src/model/ds41.mm` | Use balanced per-layer resident pinning (`0` = flat class-level pinning). |
| `MACSEEK_PF_PIN_FREE` | `1200` (unset uses balanced mode) | `src/model/ds41.mm` | Unpinned slot reserve per class for flat pinning; setting this forces flat pinning mode. |
| `MACSEEK_PF_PIN_FREE_PER_LAYER` | `30` | `src/model/ds41.mm` | Unpinned slots reserved per layer under balanced prefill pinning. |
| `MACSEEK_PF_PIN_MIN_CLASS` | `320` | `src/model/ds41.mm` | Minimum unpinned slots reserved per size class under balanced prefill pinning. |

### Speculative verification

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_VERIFY_2CB` | `1` | `src/model/ds41.mm` | Use 2-CB progressive encoding during multi-token speculative verification. |
| `MACSEEK_VERIFY_TWOPHASE` | `1` | `src/model/ds41.mm` | Two-phase `GU-first` expert streaming during speculative verification. |
| `MACSEEK_VERIFY_LATE_PF` | `1` (`0` when `MACSEEK_PF_SLOT_AUTO=1` on large slots) | `src/store/prefetch_policy.hpp` | Issue late next-layer prefetches during speculative verification. |
| `MACSEEK_SPEC_NORM_CURVE` | `1` | `src/model/spec_drafter.hpp` | Speculative drafter adaptive cost-model normalization (`1` = ratio scaling relative to `n=1`; `0` = legacy fixed ms table). |
| `MACSEEK_SPEC_EXTRAP_COST` | `0` | `src/model/spec_drafter.hpp` | Opt-in: extrapolate unvisited `K > max_seen` verify costs from observed marginal slope, price `e_cost` with continuous accepted fraction, and blend partial-hit EMA updates (`0` = legacy priors and binary `reach` pricing; `1` enables, awaiting live model benchmark). |
| `MACSEEK_SPEC_RAW_CAL` | `1` | `src/model/spec_drafter.hpp` | Accumulate raw pre-calibration probabilities (`raw_p`) in per-tier speculative acceptance calibration (`0` = calibrated probabilities). |
| `MACSEEK_SPEC_WARMUP_STEPS` | `4` | `src/model/spec_drafter.hpp` | Minimum `K=1` decode steps before locking per-`K` (`K=2..8`) verify cost EMA entries and enabling >25% `K=1` drift rescaling (`0` = legacy immediate lock). |
| `MACSEEK_SPEC_RESET_TIER_ON_SYNC` | `1` | `src/model/spec_drafter.hpp` | Reset per-tier speculative acceptance calibration priors on `SpecDrafter::sync_prompt` (`0` = retain prior-turn calibration). |
| `MACSEEK_SPEC_T1_SPLIT_CAL` | `0` | `src/model/spec_drafter.hpp` | Opt-in split of Tier 1 (`S4+`) calibration into `L == 4` and `L >= 5` buckets with independent entry (`j == 1`) and conditional tail (`j >= 2`) estimators (`1` = split calibration; `0` = legacy single-scalar Tier 1 calibration, default). |
| `MACSEEK_SPEC_TRUE_OBS_GATES` | `0` | `src/model/spec_drafter.hpp` | Opt-in: gate Tier 3 trigrams, Tier 4 bigrams, Tier 7b identifier completions, and Tier 7 Rare-IDF bigrams on raw observation counts `Top4Entry::obs` instead of recency-weighted counts (`0` = legacy weighted-count gates; `1` = true observation counts; awaiting live model benchmarks). |
| `MACSEEK_PARALLEL_WARMUP` | `1` | `src/model/ds41.mm` | Parallelize Metal pipeline compilation in `Model::warmup_verify` across worker threads (`0` = sequential). |
| `MACSEEK_VERIFY_PF_MAX_ISSUE` | `2` | `src/model/ds41.mm` | Maximum speculative verify prefetches issued per layer. |
| `MACSEEK_VERIFY_PF_REACH` | `0.50` | `src/model/ds41.mm` | Minimum token reachability probability required to prefetch predicted verify experts. |
| `MACSEEK_VERIFY_PRED_D2` | `1` | `src/model/ds41.mm` | Enable depth-2 expert prediction during speculative verification. |
| `MACSEEK_VERIFY_PRED_K2` | `4` | `src/model/ds41.mm` | Number of experts prefetched at depth 2 during speculative verification. |
| `MACSEEK_VERIFY_BATCH_IDX` | `1` | `src/kernels/attn.mm` | Batch indexer scoring across all verify tokens in one dispatch. |
| `MACSEEK_VERIFY_BATCH_LIST` | `1` | `src/kernels/attn.mm` | Batch candidate-list indexer scoring across verify tokens. |
| `MACSEEK_VERIFY_BATCH_SP` | `1` | `src/kernels/attn.mm` | Batch sparse attention across verify tokens. |
| `MACSEEK_VERIFY_IDX_TPT` | `4` | `src/kernels/attn.mm` | Tiles per threadgroup for batched verify indexer scoring. |
| `MACSEEK_VERIFY_LIST_TPT` | `4` | `src/kernels/attn.mm` | Tiles per threadgroup for batched verify candidate-list scoring. |

### Attention kernels

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_LAZY_KV_ALLOC` | `1` | `src/kernels/attn.mm` | Skip eager startup zero-fill of compressed KV (`ckv`) and indexer key (`ikey`) buffers (`1` = default lazy allocation, `0` = eager zero-fill rollback). |
| `MACSEEK_BATCH_LAYOUT_PROBES` | `1` | `src/kernels/attn.mm` | Batch startup `attn_pf2`, `attn_idx`, and prefill MoE cooperative-tensor layout probes into a single command buffer (`1` = default batched, `0` = separate probes rollback). |
| `MACSEEK_ATTN_KCHUNK` | `16384` | `src/kernels/attn.mm` | Prefill indexer key chunk size (multiple of 64). |
| `MACSEEK_ATTN_DEC_SPLIT` | `64` | `src/kernels/attn.mm` | Decode split-K rows per threadgroup (multiple of 16). |
| `MACSEEK_ATTN_DEC_HEADS` | `8` | `src/kernels/attn.mm` | Heads per sparse-attention threadgroup in decode (`8` or `16`). |
| `MACSEEK_ATTN_DEC_PACKED` | `0` | `src/kernels/attn.hpp`, `src/kernels/attn.mm` | Opt-in 8-row staged `<= 16 KiB` threadgroup-SRAM decode/verify sparse attention kernels (`attn_sparse_h8_packed`, `attn_sparse_lc_h8_packed`, `attn_sparse_lc_h8_n_packed`; `hg == 8` only; `0` = 16-row baseline, `1` = 8-row packed). |
| `MACSEEK_ATTN_DEC_FAST` | `1` | `src/kernels/attn.mm` | Tensor-op decode indexer scorer + histogram/compaction top-k (`0` = simdgroup fallback). |
| `MACSEEK_IDX_DEC_LIST_OPT` | `1` | `src/kernels/attn.mm` | 32-key aliased TG SRAM candidate-list decode scorer (`attn_idx_score_dec2_list_opt`, `1` = default, `0` = 64-key baseline rollback). |
| `MACSEEK_ATTN_DEC_MPP` | `0` | `src/kernels/attn.mm` | Route decode sparse attention through the two-pass tensor path (`1` = enabled). |
| `MACSEEK_ATTN_PF_HEADS` | `8` | `src/kernels/attn.mm` | Heads per sparse-attention threadgroup in prefill (`8` or `16`). |
| `MACSEEK_ATTN_PF_UNION` | `1` | `src/kernels/attn.mm` | Score only the per-tile union of candidate blocks on prefill layers 24..36. |
| `MACSEEK_ATTN_PF_MPP` | `1` | `src/kernels/attn.mm` | Two-pass tensor-unit prefill sparse attention (`0` = flash-style simdgroup kernel). |
| `MACSEEK_ATTN_PF_QBLOCK` | `512` | `src/kernels/attn.mm` | Queries per unfolded two-pass prefill attention block. |
| `MACSEEK_ATTN_PF_SCORE_REG` | `1` | `src/kernels/attn.mm` | Keep prefill indexer head sum in registers (`0` = threadgroup-memory epilogue). |
| `MACSEEK_ATTN_PF_FOLD` | `1` | `src/kernels/attn.mm` | Fold softmax into both passes of prefill sparse attention. |
| `MACSEEK_ATTN_PF_MFILTER` | `1` | `src/kernels/attn.hpp`, `src/kernels/attn.mm` | Filter chunk elements below running top-k minimum before merging. |
| `MACSEEK_ATTN_PF2_QBLOCK` | `64` | `src/kernels/attn.hpp`, `src/kernels/attn.mm` | Queries per pipelined block in folded two-pass prefill attention. |
| `MACSEEK_ATTN_PF2_PACKED` | `0` | `src/kernels/attn.hpp`, `src/kernels/attn.mm` | Opt-in `<= 16 KiB` packed threadgroup-SRAM folded two-pass prefill attention kernels (`attn_pf2_scores_packed` / `attn_pf2_pv_packed`; `0` = baseline, `1` = packed). |
| `MACSEEK_ATTN_PF_IDX_QBLOCK` | `256` | `src/kernels/attn.hpp`, `src/kernels/attn.mm` | Queries per pipelined block in prefill candidate-union indexer (`0` = whole chunk). |
| `MACSEEK_ATTN_PF_IDX_OPT` | `1` | `src/kernels/attn.hpp`, `src/kernels/attn.mm` | Prefill indexer optimization path: causal tile skip in `attn_idx_score_pf2` (`1` = default, `0` = baseline rollback; optional `MACSEEK_ATTN_PF_DENSE_QBLOCK` and `MACSEEK_ATTN_PF_MFILTER_2048` remain opt-in `0`). |
| `MACSEEK_ATTN_PF_DENSE_QBLOCK` | `0` | `src/kernels/attn.hpp`, `src/kernels/attn.mm` | Opt-in dense prefill index layers (L2/8/14/20) query block size (e.g. `128`; `0` = whole chunk; gated by `MACSEEK_ATTN_PF_IDX_OPT=1`). |
| `MACSEEK_ATTN_PF_MFILTER_2048` | `0` | `src/kernels/attn.hpp`, `src/kernels/attn.mm` | Opt-in Layer 20 `BS` running top-2048 threshold-filtered merge in `attn_topk_merge_f` (`0` = baseline, `1` = opt-in; gated by `MACSEEK_ATTN_PF_IDX_OPT=1` and `MACSEEK_ATTN_PF_MFILTER=1`). |

### Architecture kernels (hyper-connections and router)

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_ARCH_HC` | `"fused"` | `src/kernels/arch.mm` | Hyper-connection decode kernel variant (`"fused"`, etc.). |
| `MACSEEK_ARCH_HC_PREFILL` | `"mma"` | `src/kernels/arch.mm` | Hyper-connection prefill kernel variant (`"mma"`, etc.). |
| `MACSEEK_ARCH_HC_SPLITS` | `1` | `src/kernels/arch.mm` | Row splits for standalone hyper-connection kernel launches. |
| `MACSEEK_ARCH_HC_T` | `512` | `src/kernels/arch.mm` | Threads per threadgroup for hyper-connection kernels. |
| `MACSEEK_ARCH_ROUTER_G` | `96` | `src/kernels/arch.mm` | Threadgroup count for router matvec/top-k launches. |

### Quantized matvec, matmul, and MoE kernels

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_MV_NR` | `0` (auto) | `src/kernels/quant.mm` | Matvec rows per thread override (`0` = auto table). |
| `MACSEEK_MV_RSG` | `0` (auto) | `src/kernels/quant.mm` | Matvec simdgroups per threadgroup override (`0` = auto table). |
| `MACSEEK_MV_KS` | `0` (auto) | `src/kernels/quant.mm` | Matvec K-split factor override (`0` = auto table). |
| `MACSEEK_MV_RN_TPT` | `8` | `src/kernels/quant.mm` | Tiles per threadgroup for RMSNorm-fused matvec. |
| `MACSEEK_MVN_MM_MIN` | `8` | `src/kernels/quant.mm` | Minimum `n` where `matvec_n` switches to GEMM. |
| `MACSEEK_MVN_NR` | `0` (auto) | `src/kernels/quant.mm` | `matvec_n` rows per thread override (`0` = auto). |
| `MACSEEK_MVN_SG` | `0` (auto) | `src/kernels/quant.mm` | `matvec_n` simdgroups per threadgroup override (`0` = auto). |
| `MACSEEK_MVB_NR` | `0` (auto) | `src/kernels/quant.mm` | Exact-verify `q_mv_b` rows per thread override (`0` = auto). |
| `MACSEEK_MVB_NSG` | `0` (auto) | `src/kernels/quant.mm` | Exact-verify `q_mv_b` simdgroups per threadgroup override (`0` = auto). |
| `MACSEEK_MVB_KQUANT_EXACT` | `1` | `src/kernels/quant.mm` | Enable single-unpack `dot_b` reuse in `q_mv_b` for `Q4_K`, `Q3_K`, and `Q2_K` (`0` = fall back to per-token `Q::dot`). |
| `MACSEEK_QUANT_ALU_LUT` | `0` | `src/kernels/quant.mm`, `src/kernels/quant_blocks.h` | Opt-in branchless ALU sign/grid computation for `Q1_0`, `IQ2_XXS`, and `IQ2_XS` (`0` = baseline constant-memory LUTs, `1` = branchless ALU). |
| `MACSEEK_MXFP4_OPT` | `0` | `src/kernels/quant_support.cpp`, `src/kernels/quant.mm`, `src/kernels/quant_blocks.h` | Opt-in `MXFP4` optimizations: `RawHdr` cross-row load hoisting, 4-byte `packed_uchar4` weight loads, quad-broadcast scales, constant-memory LUT dequant, and barrier-free `ks = 1` dense `auto_cfg` (`0` = baseline, `1` = optimized). |
| `MACSEEK_MM_TILE` | `""` (auto by `n`) | `src/kernels/quant.mm` | Fused matmul tile override (`TMxTN_bNB[_sNSG]`, e.g. `128x64_b2_s4`). |
| `MACSEEK_MM_PREDEQ_N` | `512` | `src/kernels/quant.mm` | Minimum `n` to pre-dequantize weights to F16 for dense GEMM (`0` = never). |
| `MACSEEK_MOE_GU_NR` | `2` | `src/kernels/quant.mm` | Decode routed MoE gate+up rows per thread. |
| `MACSEEK_MOE_GU_KS` | `1` | `src/kernels/quant.mm` | Decode routed MoE gate+up K-split factor. |
| `MACSEEK_MOE_GU_RSG` | `4` | `src/kernels/quant.mm` | Decode routed MoE gate+up simdgroups per threadgroup. |
| `MACSEEK_MOE_D_NR` | `4` | `src/kernels/quant.mm` | Decode routed MoE down rows per thread. |
| `MACSEEK_MOE_D_KS` | `1` | `src/kernels/quant.mm` | Decode routed MoE down K-split factor. |
| `MACSEEK_MOE_D_RSG` | `2` | `src/kernels/quant.mm` | Decode routed MoE down simdgroups per threadgroup. |
| `MACSEEK_MOE_SGU_NR` | `1` | `src/kernels/quant.mm` | Decode shared MoE gate+up rows per thread. |
| `MACSEEK_MOE_SGU_KS` | `1` | `src/kernels/quant.mm` | Decode shared MoE gate+up K-split factor. |
| `MACSEEK_MOE_SGU_RSG` | `8` | `src/kernels/quant.mm` | Decode shared MoE gate+up simdgroups per threadgroup. |
| `MACSEEK_MOE_SD_NR` | `2` | `src/kernels/quant.mm` | Decode shared MoE down rows per thread. |
| `MACSEEK_MOE_SD_KS` | `1` | `src/kernels/quant.mm` | Decode shared MoE down K-split factor. |
| `MACSEEK_MOE_SD_RSG` | `4` | `src/kernels/quant.mm` | Decode shared MoE down simdgroups per threadgroup. |
| `MACSEEK_MOE_GU_DEDUP` | `-1` (auto on supported quants for `n >= 2`) | `src/kernels/quant.mm` | Force verify routed gate+up expert deduplication (`0` = off, `1` = on, `-1` = auto). |
| `MACSEEK_MOE_GU_U2` | `2` | `src/kernels/quant.mm` | Verify gate+up dedup bucket mode: `0` = `u1+uM`, `1` = `u1+u2_r1+uM3+`, `2` = `u1+u2_r2+uM3+`. |
| `MACSEEK_MOE_GU_UM8` | `0` | `src/kernels/quant_support.cpp`, `src/kernels/quant.mm`, `src/core/startup.cpp` | Opt-in 8-token tile (`MT=8`, `q_moe_gu_t_r_uM8_<type>_r1`) for verify routed gate+up shared experts with `nu >= 5` when `n >= 5` (`1` = enable; `0` = keep 4-token tile `q_moe_gu_t_r_uM_<type>_r1` for all `nu`). Experts with `nu` 2..4 stay on `MT=4` even when enabled. |
| `MACSEEK_MOEP_TM` | `64` | `src/kernels/quant.mm` | Token tile size for prefill MoE GEMMs. |
| `MACSEEK_MOEP_PATH` | `1` | `src/kernels/quant.mm` | Prefill MoE kernel family: `1` = register dequant (`q_moe_r*`), `0` = threadgroup dequant (`q_moe_mm_*`). |
| `MACSEEK_MOEP_LAYOUT_CHECK` | `1` | `src/kernels/quant.mm` | Run a one-time startup GPU cooperative-tensor layout probe before using prefill MoE register path (`1` = probe and fall back to path `0` on mismatch; `0` = skip probe). |
| `MACSEEK_MOEP_SHDENSE` | `1` | `src/kernels/quant.mm` | Run prefill shared expert via pre-dequantized F16 dense GEMMs (`0` = grouped kernels). |
| `MACSEEK_MOEP_DEQQ_OPT` | `0` | `src/kernels/quant.mm`, `src/kernels/quant_support.cpp` | Opt-in optimized prefill register-path `QDeqq` (2 KB TG-staged `IQ2_S`, vectorized loads, `MXFP4`/`Q4_K`/`Q3_K`/`Q2_K` specializations), `TK=64` gate/up+down for `MXFP4`, and `TK=64` down-projection for `IQ1_S`/`IQ1_M`/`Q1_0` (`0` = baseline default kernels and `TK=32` shapes, `1` = optimized). |
| `MACSEEK_MOEP_RGU64` | `64x16k{64\|32}s4` | `src/kernels/quant_support.cpp`, `src/kernels/quant.mm` | Prefill register-path routed gate+up 64-token tile shape (`TMxTNkTKsNSG` or `0` to disable). |
| `MACSEEK_MOEP_RGU48` | `48x16k{64\|32}s4` | `src/kernels/quant_support.cpp`, `src/kernels/quant.mm` | Prefill register-path routed gate+up 48-token tile shape (`TMxTNkTKsNSG` or `0`). |
| `MACSEEK_MOEP_RGU` | `32x32k{64\|32}s4` | `src/kernels/quant_support.cpp`, `src/kernels/quant.mm` | Prefill register-path routed gate+up 32-token tile shape (`TMxTNkTKsNSG` or `0`). |
| `MACSEEK_MOEP_RGU16` | `16x32k{64\|32}s4` | `src/kernels/quant_support.cpp`, `src/kernels/quant.mm` | Prefill register-path routed gate+up 16-token tile shape (`TMxTNkTKsNSG` or `0`). |
| `MACSEEK_MOEP_RD64` | `64x32k{64\|32}s4` | `src/kernels/quant_support.cpp`, `src/kernels/quant.mm` | Prefill register-path routed down 64-token tile shape (`TMxTNkTKsNSG` or `0`). |
| `MACSEEK_MOEP_RD48` | `48x32k{64\|32}s4` | `src/kernels/quant_support.cpp`, `src/kernels/quant.mm` | Prefill register-path routed down 48-token tile shape (`TMxTNkTKsNSG` or `0`). |
| `MACSEEK_MOEP_RD` | `32x64k{64\|32}s4` | `src/kernels/quant_support.cpp`, `src/kernels/quant.mm` | Prefill register-path routed down 32-token tile shape (`TMxTNkTKsNSG` or `0`). |
| `MACSEEK_MOEP_RD16` | `16x64k{64\|32}s4` | `src/kernels/quant_support.cpp`, `src/kernels/quant.mm` | Prefill register-path routed down 16-token tile shape (`TMxTNkTKsNSG` or `0`). |

---

## Tier 3: Internal debug, profiling, and test variables

Diagnostic dumps, profiling overrides (some intentionally produce wrong outputs to isolate GPU compute from SSD I/O), and test-harness switches.

### Internal diagnostics and profiling

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_PROF` | `0` | `src/model/ds41.mm` | Print per-step profiling breakdown to stderr (`1` = enabled). |
| `MACSEEK_PROF_FORCE` | `0` | `src/model/ds41.mm` | **Profiling only (wrong output)**: `1` forces fixed expert IDs, `2` forces resident-only GPU-only decode without SSD I/O. |
| `MACSEEK_VERIFY_PROF` | `0` | `src/model/ds41.mm` | Print speculative verification per-stage timing breakdown (`1` = enabled). |
| `MACSEEK_PRED_DBG` | `0` | `src/model/ds41.mm` | Print expert predictor accuracy and prefetch diagnostics (`1` = enabled). |
| `MACSEEK_DBG_DUMP` | unset | `src/model/ds41.mm` | Output file path for dumping per-layer decode activations and routing checkpoints. |
| `MACSEEK_DBG_EROW` | unset | `src/model/ds41.mm` | When set alongside `MACSEEK_DBG_DUMP`, also dump Engram row values during decode. |
| `MACSEEK_DBG_HASH` | unset | `src/model/ds41.mm` | Dump Engram hash computations for debugging (disables Engram overlap). |
| `MACSEEK_DBG_PF` | unset | `src/model/ds41.mm` | Output file path for dumping prefill per-layer row-0 checkpoints. |
| `MACSEEK_DEC_SKIP` | `0` | `src/model/dec_layer.mm` | **Profiling/debug only**: bitmask to skip decode stages/barriers (`0` = run everything). |
| `MACSEEK_MOEP_SKIP` | `0` | `src/kernels/quant.mm` | **Profiling/debug only**: bitmask to skip prefill MoE sub-kernels (`0` = run everything). |

### Test-only variables

| Variable | Default | Owning file(s) | Description |
|---|---|---|---|
| `MACSEEK_TEST_MODEL` | `0` | `tests/test_rollback_checkpoint.mm` | Enable optional end-to-end `ds41::Model` checkpoint/rollback test with real GGUF weights (equivalent to `--model`). |
| `MACSEEK_VISION_GOLDEN_DIR` | `""` | `tests/test_vision.mm` | Directory containing `golden_patches.bin`, `golden_embeds.bin`, and `test_card.png` for optional real 32-layer `mmproj` parity verification in `test_vision`. |
