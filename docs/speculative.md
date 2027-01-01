# 0-ULP Bit-Exact Speculative Decoding (`MACSEEK_SPEC=8`)

MacSeek ships a built-in, zero-weight speculative decoding engine enabled by default (`MACSEEK_SPEC=8`) for greedy
generation in `macseek gen`, `macseek serve`, and `macseek bench --spec 8`. Every verified token is **0-ULP bit-exact**
with single-token `Model::decode()` across all context lengths (verified to 256/256 and 512/512 exact hashes and 0-byte
CLI diff vs `MACSEEK_SPEC=0`).

## Architecture

### 1. Zero-Weight Multi-Tier Drafter (`src/model/spec_drafter.hpp` — `SpecDrafter v6.2`)

No external draft weights are loaded, preserving 100% of the **45.40 GiB** expert arena (6,440 slots = 41.9% residency).
The drafter operates purely on the token history and model logit margins (`last_margin_`), selecting an adaptive verify
width `K` by evaluating every integer `k` in `2..max_k` (default `max_k = 8`, including odd widths such as 3, 5, and 7)
via a split hit/miss cost-model DP against calibrated verify costs `C[k]`, falling back to `K=1` when no width beats
`K=1` by the required margin:

| Tier | Mechanism | Where it wins |
|---|---|---|
| `S4+` / `S3` | Suffix match (≥4 tokens / 3 tokens) over prompt + generated output | Code edits, CJK, math derivations, long-context quoting |
| `Rs` | Resync cursor into history after a mismatch (re-locks within ~8 tokens) | Repeated JSON/YAML schemas, near-copy spans |
| `By` | Byte/character-level suffix continuation | Subword & identifier boundaries |
| `Tri` / `Bi` | Margin-tagged trigram / bigram table (tracks forced vs contextual entries) | Recurring domain phrases, boilerplate |
| `Ra` | IDF rare-token PPM predictor | Rare domain terms & symbols |
| `In` | Tier 7b mid-word identifier completion + Tier 8 structural line-indentation carry-over (`cur_indent_` with dedent guard) | Python/C++ identifiers and indentation (`In 15/23` on Python, `13/14` at 200K) |

Online per-position `tier_of[8]` calibration continuously updates acceptance probabilities (accumulating raw
pre-calibration probabilities by default via `MACSEEK_SPEC_RAW_CAL=1`) so novel prose falls back to `K=1` cleanly with
zero regression. For Tier 1 (`S4+`), opt-in `MACSEEK_SPEC_T1_SPLIT_CAL=1` splits internal calibration into short
(`L == 4`) and long (`L >= 5`) suffix buckets with independent entry (`j == 1`) and conditional tail (`j >= 2`)
estimators, preventing noisy 4-token misses from truncating confirmed multi-token copy spans while adapting downward on
divergent tails; the default `0` preserves legacy single-scalar Tier 1 calibration until live-model wall-time
benchmarks are recorded. Under normalized curve scaling (`MACSEEK_SPEC_NORM_CURVE=1`), `MACSEEK_SPEC_WARMUP_STEPS=4` defers
locking per-`K` (`K=2..8`) verify cost EMA entries until 4 `K=1` steps have been observed and rescales locked `K=2..8`
priors whenever `K=1` latency drifts by more than 25%.

For multi-turn serving, `SpecDrafter::sync_prompt(toks, n, ckpt_pos)` and `SpecDrafter::rollback_to(target_len)` reuse
drafter state across turns without rebuilding history from scratch: when the incoming prompt extends the current history
it ingests only the new suffix (`SyncMode::Incremental`); when a new turn diverges at or after a saved checkpoint it
rolls back post-checkpoint suffix chains, byte-index links, Top-4 tables, unigram counts, and indentation state (bounded
by `max_undo_tokens`, default `8192`) via `rollback_to` (`SyncMode::RolledBack`); otherwise it falls back to a full
reset (`SyncMode::FullReset`). On `Incremental` and `RolledBack` turns, `sync_prompt` also resets per-tier acceptance
calibration priors by default (`MACSEEK_SPEC_RESET_TIER_ON_SYNC=1`, preserving cost EMA) so prior-turn acceptance rates
do not bias a new prompt domain.

### 2. 0-ULP Bit-Exact Multi-Token Verification (`Model::verify_step`)

To guarantee bitwise-identical greedy outputs to `n=1` decode under Metal fast-math, every multi-token kernel preserves
the exact per-(row, token) accumulation order of `n=1`:

- **Dense matvecs (`q_mv_b`):** Virtual-`ks` F32 threadgroup-staged `x` (runs all `ks` K-splits inside one simdgroup
  with zero barriers, matching `q_mv`'s exact `ks` reduction order; `QB_Q5K` uses `half4` unpack).
- **Routed MoE gate+up (`q_moe_gu_t_r_{u1,u2,uM}`):** 0-ULP bit-exact `IQ1_S` / `IQ2_XXS` `dot_b` with **3-way
  GPU-indirect deduplication** (`u1` single-use, `u2_r2` 2-use with `#pragma clang loop unroll(disable)` + single-`Block`
  unpack, `uM3+` 3+-use on the `MT=4` tile, plus opt-in `MACSEEK_MOE_GU_UM8=1` routing `nu >= 5` experts to the
  single-pass `uM8` `MT=8` tile). Deduplicated experts are read and decoded once across tokens (`0/20480` bit-exact in
  `test_quant_moe`).
- **Routed MoE down (`q_moe_down_t_r_b`):** 4-row `RawHdr` hoisting (`QB_IQ1S_T` / `QB_IQ2XXS_T`, 0 B TG mem), preserving
  exact per-token expert-slot accumulation order.
- **Hyper-connections & router:** L2-co-scheduled `arch_hc_step_n` across all `n` tokens on the same chunk; exact BF16
  fused router (`arch_router_fused_bf16_n`) with unrolled `acc[8]`.
- **Indexer & sparse attention:** Concurrent batched verify (`attn_idx_score_dec2_n` + 2D batched `compact`/`final` on
  full-scan layers L2/8/14/20; `tile_qmask` skip + GPU-indirect `attn_idx_score_dec2_list_n` / `attn_topk_compact_u` on
  candidate-list layers L24/28/32/36; concurrent `encode_sparse_verify` using staged KV).
- **2-CB progressive encoding (`MACSEEK_VERIFY_2CB=1`):** `CB1` encodes `embed + L0..L1` in `0.07 ms` and commits
  immediately; `CB2` (`L2..L39 + head`) encodes on CPU while GPU executes `L0 RoutedDown + 2× engram_kv + L1`.
- **Two-Phase I/O & speculative LFU hygiene:**
  - `ensure(l, uniq_ids, n_uniq, n_firm)`: only token 0 (`n_firm`) bumps LFU during verify; accepted draft tokens
    (`1..keep-1`) commit LFU accesses post-verify (`commit_access`), while rejected drafts stay cold.
  - Two-phase `GU-first` 384 KiB reads (`vgo` releases `RoutedGu` while SSD finishes `RoutedDown`; `vgo_dn` releases `RoutedDown`).
  - Confidence-gated `Q4_0` next-layer prefetch (`draft_reach >= 0.50`, `d=1` + `d=2` with bias EMA) runs after `vgo` in
    parallel with GPU `RoutedGu`.
- **Fast rollback (`< 3 µs`):** Commits only `keep` KV window rows from `V.kv_stage`, restores the 4 compressor partial
  states (`V.cst_bak`, ≤32 KiB) and replays the `keep` prefix, and rewinds `EngramHasher` to `hs_bak + keep`.

## Verified Results (DeepSeek-V4.1-Flash-1214 Unsloth `UD-IQ1_S`, 64GB+ Mac, `89c2cf6`)

All runs `swap_grew=false`, 100% bit-exact vs `n=1`:

| Workload | `n=1` Base (cold / warm) | **Live `--spec 8`** | Speedup (vs base / warm) | Draft Accept | Exactness |
|---|---:|---:|---:|---:|---|
| CJK (256 tok) | `24.78` / `26.06 tok/s` | **`44.86 tok/s`** | `1.81×` / `1.72×` | `95.7%` (201/210) | `256/256` (`c419ca301cc280d2`) |
| C++ code (256 tok) | `25.11` / `26.21 tok/s` | **`44.23 tok/s`** | `1.76×` / `1.69×` | `98.5%` (191/194) | `256/256` (`17fa877fa832044b`) |
| Math (256 tok) | `26.01` / `26.89 tok/s` | **`33.05 tok/s`** | `1.27×` / `1.23×` | `72.5%` (124/171) | `256/256` (`8b033158ad25c922`) |
| Chat (256 tok) | `24.97` / `26.27 tok/s` | **`29.49 tok/s`** | `1.18×` / `1.12×` | `77.8%` (70/90) | `256/256` (`f5fd467afa6be768`) |
| 199K sustained (512 tok) | `23.81` / `25.42 tok/s` | **`26.94 tok/s`** | `1.13×` / `1.06×` | `59.8%` (146/244) | `512/512` (`353bee3673cdd749`) |
| Python code (256 tok) | `25.20` / `26.21 tok/s` | **`26.37 tok/s`** | `1.05×` / `1.01×` | `51.8%` (43/83) | `256/256` (`04c22c814513c658`) |
| Chat-think (256 tok) | `25.58` / `26.72 tok/s` | **`26.06 tok/s`** | `1.02×` / `0.98×` | `40.4%` (40/99) | `256/256` (`b5d4b2f4ece1b5fc`) |
| En prose (256 tok) | `25.04` / `26.47 tok/s` | **`25.85 tok/s`** | `1.03×` / `0.98×` | `0.0%` (0/8, skips) | `256/256` (`7ae61c36b8ac041d`) |
| 199K prose (256 tok) | `23.33` / `25.73 tok/s` | **`25.71 tok/s`** | `1.10×` / `1.00×` | `50.0%` (36/72) | `256/256` (`f6bbc545b815ec15`) |
| JSON (256 tok) | `23.38` / `25.88 tok/s` | **`25.63 tok/s`** | `1.10×` / `0.99×` | `48.1%` (38/79) | `256/256` (`4759e77c0bc9cde9`) |
| 31K prose (256 tok) | `22.77` / `25.48 tok/s` | **`25.52 tok/s`** | `1.12×` / `1.00×` | `53.4%` (47/88) | `256/256` (`6b52575c46fe0dc4`) |

**Verify oracle ceilings (`macseek bench --verify-exact K`):**
- `31K K=4` ORACLE: **`44.41 tok/s`** (`90.07 ms/step`, `gpu_wait 70.07 ms`, `encode 0.07 ms`)
- `31K K=6` ORACLE: **`46.53 tok/s`** (`127.96 ms/step`, `gpu_wait 98.35 ms`, `encode 0.07 ms`)
- `200K K=4` ORACLE: **`45.39 tok/s`** (`88.12 ms/step`, `gpu_wait 73.10 ms`, `encode 0.07 ms`)

## Controls

- `MACSEEK_SPEC=8` (default; set `0` or pass `--spec 0` to disable speculative decoding)
- `MACSEEK_SPEC_NORM_CURVE=1` (default; rescales unmeasured `K=2..8` cost priors from live `K=1` latency using dimensionless reference ratios; set `0` to restore legacy fixed-millisecond priors)
- `MACSEEK_SPEC_EXTRAP_COST=0` (default; opt-in — set `1` to extrapolate unvisited `K > max_seen` verify costs from the observed marginal slope, price `e_cost` using continuous expected accepted fraction `(e_toks - 1) / (k - 1)`, and blend partial-hit EMA updates across hit/miss buckets; `0` keeps legacy priors and binary `reach` pricing until live model benchmarks are recorded)
- `MACSEEK_SPEC_RAW_CAL=1` (default; accumulate raw pre-calibration probabilities in per-tier calibration; set `0` to use calibrated probabilities)
- `MACSEEK_SPEC_WARMUP_STEPS=4` (default; minimum `K=1` steps before locking per-`K` cost EMA entries and enabling >25% `K=1` drift rescaling; set `0` for immediate lock)
- `MACSEEK_SPEC_RESET_TIER_ON_SYNC=1` (default; reset per-tier acceptance calibration priors on `SpecDrafter::sync_prompt`; set `0` to retain prior-turn calibration)
- `MACSEEK_SPEC_T1_SPLIT_CAL=0` (default; legacy single-scalar Tier 1 calibration; set `1` to opt into splitting Tier 1 calibration into `L == 4` and `L >= 5` buckets with independent entry and conditional tail estimators)
- `MACSEEK_SPEC_TRUE_OBS_GATES=0` (default opt-in pending live model benchmarks; set `1` to gate Tier 3 trigrams, Tier 4 bigrams, Tier 7b identifier completions, and Tier 7 Rare-IDF bigrams on raw observation counts `Top4Entry::obs` instead of recency-weighted counts; `0` = legacy weighted-count gates)
- `MACSEEK_SPEC_ADAPT=0` (default, opt-in; set `1` to enable per-request adaptive gating: a rolling window of the last 8 spec verify steps, >=6 samples, disables speculation for the rest of the request when >20% slower in ms/token than the measured `K=1` decode baseline)
- `MACSEEK_SPEC_ADAPT_WARM=2` (default when `MACSEEK_SPEC_ADAPT=1`; number of timed `K=1` baseline samples after the cold first decode step, clamped `0..8`; `0` disables gating)
- `MACSEEK_VERIFY_2CB=1` (2-CB progressive verify encoding)
- `MACSEEK_VERIFY_TWOPHASE=1` (Two-Phase `GU-first` verify I/O)
- `MACSEEK_VERIFY_LATE_PF=1` (overlap `prefetch_next_n` with GPU `RoutedGu`)
- `MACSEEK_VERIFY_PF_REACH=0.50`, `MACSEEK_VERIFY_PF_MAX_ISSUE=2`, `MACSEEK_VERIFY_PRED_D2=1`
- `macseek bench --spec 8 --warm-ctrl 1` (live drafter benchmark with warm `n=1` control)
- `macseek bench --verify-exact K` (oracle + forced-rollback bit-exactness verification)

---

### Historical Note: DSpark External Draft (2026-10-31)

An earlier evaluation of the external 7.6 GB `dspark` draft model (`--spec-type draft-dspark`, `n_max=4`) showed only
39% acceptance on short prompts while shrinking the expert arena by ~23% and adding ~10 ms draft overhead (~1.1× net).
That result motivated the zero-weight `SpecDrafter` + 0-ULP verify architecture above, which keeps the full 45.40 GiB
expert arena intact.
