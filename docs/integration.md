# Integration design — decode, verify, and prefill schedules

## Decode token schedule (batch 1 — `Model::decode`)

Routing is data-dependent and misses must be read from SSD by the CPU, so each layer has one GPU→CPU→GPU handshake
(`rdy` / `go` / `go_dn`). Everything stays on the GPU in a single pre-encoded command buffer (or a 2-CB progressive pair
when `!can_use_pre`).

```
CB (pre-encoded during prior token's ~2.1 ms head tail, or 2-CB progressive: CB1=embed+L0..L1, CB2=L2..L39+head):
  embed row (CPU pread -> GPU dequant) ; engram rows fetched async on CPU while embed + L0 execute (eng_ev)
  layer l (0..39):
    hc_attn (+ engram at L1/L14) ; projections (q_a, kv, c_kv/c_gate, idx_proj) ;
    q_a_norm + kv_window + compress ; q_b (+ idx_qb) ; indexer + sparse_attn (fused last-TG combine) ;
    o_a -> o_b ; hc_ffn ;
    exact BF16 router -> rids/rw + Q4_0 pred_w (next-layer prediction) ;
    updateFence -> SIGNAL(rdy, l) -> waitFence ;
    [GPU gap work: shared expert gate/up + down (MACSEEK_DEC_SYNC=shared)] ;
    updateFence -> WAIT(go, l) -> waitFence ;
    routed gate+up (GPU pointer table P.tbl[l]) ;
    updateFence -> WAIT(go_dn, l) -> waitFence ;   // Two-Phase I/O: GU starts while SSD finishes down!
    routed down
  head: hc_out + output head (Q6_K) + GPU argmax / Gumbel / top-k
CPU (per layer l):
  spin on rdy(l) ; ensure(l, rids) -> write P.tbl[l] ;
  all-hit:  signal go + go_dn immediately -> cancel stale prefetches -> update bias EMA -> prefetch(l+1)
  miss:     cancel stale prefetches -> wait_gu() -> signal go -> [update bias + prefetch(l+1) while GPU runs GU]
            -> wait() -> signal go_dn
```

- **Next-token pre-encoding (`MACSEEK_DEC_PRE_ENCODE=1`):** Token `t+1`'s body (`embed + L0..L39`) is recorded on the
  CPU during token `t`'s ~2.1 ms `L39 RoutedDown + head` GPU tail (`encode_ms ~0.01 ms`).
- **2-CB progressive decode (`MACSEEK_DEC_2CB=1`):** When `P.pre` is empty (after prefill or `verify_step`), `CB1`
  encodes `embed + L0..L1` (`~0.05 ms`) and commits immediately while `CB2` (`L2..L39 + head`) encodes in parallel with
  GPU executing `L0 RoutedDown + 2× engram_kv + L1` (`-0.51 ms/tok`).
- **Two-Phase I/O (`MACSEEK_DEC_TWOPHASE=1`):** Experts load `gate+up` chunks before `down` chunks (384 KiB chunks,
  8 threads, `cv_.notify_all()` on multi-chunk batches). `go` releases routed gate+up as soon as `wait_gu()` completes,
  overlapping `down` SSD reads and CPU `prefetch_predicted` with GPU gate+up.
- **L0 token-ID memo + `Q4_0` bias-corrected EMA predictor:** Layer 0 prefetches from `P.l0_tab[tok]`; layers `1..39`
  run quantized `Q4_0` `P.pred_w[l+1]` (`-39.3 MB` RAM vs `Q8_0`) adjusted by per-layer/expert EMA of `(actual − predicted)`.

## Multi-token speculative verify schedule (`Model::verify_step`, `n = 2..8`)

Used by default (`MACSEEK_SPEC=8`) for greedy generation via `SpecDrafter v6.2` (see [speculative.md](speculative.md)):
- **2-CB progressive encoding (`MACSEEK_VERIFY_2CB=1`):** `CB1` encodes `embed + L0..L1` (`0.07 ms`) and commits; `CB2`
  (`L2..L39 + head`) encodes during `L0 RoutedDown + 2× engram_kv + L1`.
- **0-ULP bit-exact kernels:** Virtual-`ks` F32-staged `q_mv_b`, L2-co-scheduled `arch_hc_step_n`, exact BF16
  `arch_router_fused_bf16_n`, batched verify indexer/sparse attention, 3-way GPU-indirect routed gate+up (`u1+u2_r2+uM3+`),
  4-row `RawHdr` hoisted `q_moe_down_t_r_b`.
- **Two-Phase I/O + speculative LFU:** Only token 0 (`n_firm`) bumps LFU during `ensure()`; accepted drafts (`1..keep-1`)
  commit LFU accesses post-verify (`commit_access`). Confidence-gated `d=1/d=2` prefetch (`draft_reach >= 0.50`) runs
  after `vgo` in parallel with GPU `RoutedGu`.
- **Rollback (`< 3 µs`):** Commits `keep` staged KV rows, restores compressor partials (`V.cst_bak`) + replays `keep`
  prefix, and rewinds `EngramHasher`.

## Prefill chunk schedule (`n` tokens, default `MACSEEK_CHUNK=4096`)

Per layer:
1. **Single-`x16` attention projections (`MACSEEK_PF_X16=1`):** Converts `P.x` (40 MB) once and `P.qrn` (10 MB) once into
   dead `P.aout` scratch instead of 2–5× via `mm_scratch`, then dispatches `encode_matmul_h` directly (`main_gpu -86 ms/chunk`).
2. **Attention + router:** Folded-softmax two-pass sparse attention (`attn_sparse_pf2.metal`) + register-epilogue indexer.
3. **Grouped MoE + `pchain` GPU overlap (`MACSEEK_PF_OVERLAP=1`):** Experts run in groups (`moe_group`) chained via
   `MTLEvent pchain`; the final group (`prev_moe_tail`) stays in flight on GPU while CPU encodes and commits layer
   `l+1`'s attention CB waiting on `pchain` (`16K prefill 499.2 tok/s`, `4K @ 31K 473.9 tok/s`).
4. **Scan-resistant residency:** Token-weighted prefill LFU (`MACSEEK_PF_WEIGHTED_LFU=1`) + balanced per-layer pinning
   (`pin_layer_resident`, `MACSEEK_PF_PIN_BALANCED=1`) pins hot resident experts per layer before `prefetch(l+1)` runs.
5. **Engram lookahead (`MACSEEK_ENGRAM_AHEAD=1`):** Fetches chunk `i+1`'s Engram rows asynchronously while chunk `i` computes.
6. **Multimodal (VL) chunk handling (`src/model/ds41.mm`):** When `vl_spans` intersects the current chunk (`has_vl = n_vl_chunk > 0`):
   - Intersecting image-span positions populate `P.vl_mask` (`1` = image token), `P.vl_pos`, `P.vl_emb`, and `eng_mask_u8`
     (`0` = image token, `1` = text).
   - `EngramHasher` receives `eng_mask_u8` so image tokens act as dead tokens blocking n-grams, and `MACSEEK_ENGRAM_AHEAD`
     prefetch is skipped across VL chunks.
   - `!has_vl` gates both `dec` (`dec = (n == 1) && !has_vl`) and `can_use_pre`, ensuring VL chunks always run the fresh
     encode path rather than reusing a pre-encoded decode command buffer.
   - In the fresh encode path: `encode_vl_embed` overwrites image-span rows in `h` right after `encode_embed`; Engram
     layers (1, 14) pass `P.vl_mask` to `encode_engram_gate` to shut the gate on image-span tokens; and the router calls
     `encode_router_topk_vl` with `L.bias_vl` (`exp_probs_b_vl.bias`) when present.
7. **Split per-layer Engram sync (`MACSEEK_ENGRAM_SPLIT_SYNC=0`, opt-in):** Splits `tk0`/`tk1` waits to Layer 1 and Layer 14
   across prefill/VL (`lazy_ekv`), single-token decode (`dec_engram_overlap` with `engram_bg == 0`), and `verify_step`, and
   reuses the saved `EngramHasher::State` on `engram_ahead` hits instead of re-hashing. GPU/SSD overlap
   timings are untested until verified on hardware.

## State snapshot

`save_state` / `load_state` persist window rings, compressed KV + index keys for source layers, compressor partial
groups, engram token history, and `pos_` (bit-exact on reload). `snapshot()` / `restore()` provide in-memory rollback
for `bench --verify-exact` and `--spec` runs.

## Memory at runtime (64GB+ Macs measured baseline; portable auto-sizing)

- Default startup budgeting (`MACSEEK_AUTO_ARENA=0`, default) keeps the validated `45.5 GiB` cap and `60.0 GiB` GPU
  budget while clamping `gpu_budget - self_footprint - planned` to `0` on underflow.
- Portable startup budgeting (`MACSEEK_AUTO_ARENA=1`, opt-in) queries `Device::get().recommended_working_set()`, reserves
  `MACSEEK_GPU_MARGIN_GB=1.0` GiB, clamps to host `MemStatus::available` minus headroom/planned and to the model's 100%
  coalesced expert working set, and treats unset/zero `MACSEEK_ARENA_CAP_GB` and `MACSEEK_GPU_BUDGET_GB` as automatic.
  Auto mode remains opt-in until hardware-verified end-to-end across tiers; 96/128/192 GB Macs are untested.
- Measured 64GB+ Mac tuned baseline (`iogpu.wired_limit_mb=62259`, `MACSEEK_GPU_BUDGET_GB=60.0`): resident dense
  weights ~6.15 GiB (`mlock`-wired) + attention state ~0.77 GiB @ 200K + aliased prefill scratch (`P.pf_ws`, 1 GiB) +
  verify scratch (~8.5 MB) + expert arena **`45.40 GiB`** (`MACSEEK_ARENA_CAP_GB=45.5`, 6,440 slots = 41.9% of all
  experts). Peak footprint ~56.4 GiB with `swap_grew=false`.
