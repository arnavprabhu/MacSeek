// Attention module host side: state allocation, rope tables, encode functions.
#include "kernels/attn.hpp"
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "core/env.hpp"
#include "kernels/quant.hpp"

namespace ms::attn {

// ---- argument structs (must match the .metal side) ----
struct KvArgs { int start, n, ring, actq; };
struct CompArgs { int start, n, ratio, j0, actq; };
struct StateArgs { int start, first, ratio; };
struct CommitArgs { int start, first; };
struct QuantArgs { uint32_t n; int mode; };
struct IdxDecArgs { int pos, len, nvirt, list_mode, actq, tiles_per_tg, cand_src; };
struct TopkArgs { int n, k, list_mode; };
struct IdxDec2Args { int pos, len, nvirt, actq, tiles_per_tg, cand_src, krows; };
struct IdxDec2NArgs { int start, n, ratio, nvirt, tiles_per_tg, cand_src, krows, qrows, sc_stride, bsc_stride; };
struct DecUnionArgs { int n, mask_words, cap, tpt, per_tg; };
struct CompactUArgs { int k, cap, per_tg, sc_stride, cand_stride, start, ratio, mode; };
struct FinalUArgs { int k, sc_stride, cand_stride, start, ratio, mode; };
struct CompactArgs { int n, k, cap, per_tg; };
struct FinalArgs { int n, k, list_mode; };
struct IdxQArgs { int start, n, actq; };
struct IdxPfArgs { int start, n, ratio, kc0, kc, ld_s, use_mask, mask_words, cand_src, krows, qrows, causal_skip; };
struct MergeArgs { int n, k, cnt, ld_s, base, first; };
struct UnionArgs { int n, mask_words, cap; };
struct IdxPfListArgs { int start, n, ratio, kc0, kc, ld_s, mask_words, cap, qrows; };
struct MergeListArgs { int n, k, kc, ld_s, base, first, cap; };
constexpr int kUnionCap = 2 * kCandBlocks;
struct FinArgs { int k, mode, mask_words; };
struct SparseArgs { int start, nq, chunk_start, ntop, splits, rows_per_split; float scale; };
struct CombArgs { int pos, splits; };
struct PfArgs { int start, nq, q0, chunk_start, ntop, R; float scale; };

Options Options::from_env() {
  Options o;
  o.actq = env_int("MACSEEK_ACTQ", 0) != 0;  // default 0: matches the llama.cpp oracle best (KL 0.003 vs 0.013)
  o.max_pos = (int)env_int("MACSEEK_MAX_POS", o.max_pos);
  o.key_chunk = (int)env_int("MACSEEK_ATTN_KCHUNK", o.key_chunk);
  o.dec_rows_split = (int)env_int("MACSEEK_ATTN_DEC_SPLIT", o.dec_rows_split);
  o.dec_heads_tg = (int)env_int("MACSEEK_ATTN_DEC_HEADS", o.dec_heads_tg);
  o.dec_sparse_packed = dec_sparse_packed_from_env(o.dec_sparse_packed);
  o.pf_heads_tg = (int)env_int("MACSEEK_ATTN_PF_HEADS", o.pf_heads_tg);
  o.dec_fast_index = env_int("MACSEEK_ATTN_DEC_FAST", 1) != 0;
  o.dec_list_opt = env_int("MACSEEK_IDX_DEC_LIST_OPT", 1) != 0;
  o.pf_cand_union = env_int("MACSEEK_ATTN_PF_UNION", 1) != 0;
  o.pf_mpp = env_int("MACSEEK_ATTN_PF_MPP", 1) != 0;
  o.dec_mpp = env_int("MACSEEK_ATTN_DEC_MPP", 0) != 0;
  o.pf_qblock = (int)env_int("MACSEEK_ATTN_PF_QBLOCK", o.pf_qblock);
  o.pf_score_reg = env_int("MACSEEK_ATTN_PF_SCORE_REG", 1) != 0;
  o.pf_fold_softmax = env_int("MACSEEK_ATTN_PF_FOLD", 1) != 0;

  o.pf2_qblock = pf2_qblock_from_env(o.pf2_qblock);
  o.pf2_packed = pf2_packed_from_env(o.pf2_packed);
  apply_pf_idx_opt_env(o);
  return o;
}

void make_rope_table(float* dst, int max_pos, bool yarn) {
  const int dim = kRD;
  const double base = yarn ? 160000.0 : 10000.0;
  float f[32];
  for (int i = 0; i < 32; i++) f[i] = (float)(1.0 / std::pow(base, (double)(float)(2 * i) / dim));
  if (yarn) {
    const double factor = 16, orig = 65536, beta_fast = 32, beta_slow = 1;
    auto corr = [&](double rot) { return dim * std::log(orig / (rot * 2 * M_PI)) / (2 * std::log(base)); };
    double low = std::max(std::floor(corr(beta_fast)), 0.0);
    double high = std::min(std::ceil(corr(beta_slow)), (double)dim - 1);
    for (int i = 0; i < 32; i++) {
      float ramp = std::clamp((float)((i - low) / std::max(high - low, 1e-3)), 0.0f, 1.0f);
      float smooth = 1.0f - ramp;
      f[i] = f[i] / (float)factor * (1.0f - smooth) + f[i] * smooth;
    }
  }
  const int blk = 4096;
  const float* fp = f;
  dispatch_apply((max_pos + blk - 1) / blk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
    int p1 = std::min(max_pos, (int)(b + 1) * blk);
    for (int p = (int)b * blk; p < p1; p++)
      for (int i = 0; i < 32; i++) {
        float a = (float)p * fp[i];
        dst[(size_t)p * 64 + 2 * i] = (float)std::cos((double)a);
        dst[(size_t)p * 64 + 2 * i + 1] = (float)std::sin((double)a);
      }
  });
}

void init(State& s, const Options& o) {
  auto& d = Device::get();
  s.opt = o;
  s.rope_plain = d.alloc((size_t)o.max_pos * 64 * 4, "attn.rope_plain", false);
  s.rope_yarn = d.alloc((size_t)o.max_pos * 64 * 4, "attn.rope_yarn", false);
  make_rope_table((float*)s.rope_plain.cpu(), o.max_pos, false);
  make_rope_table((float*)s.rope_yarn.cpu(), o.max_pos, true);
  for (int L = 0; L < kLayers; L++) s.win[L] = d.alloc((size_t)kWin * kD * 2, "attn.win");
  const bool lazy_kv_alloc = env_int("MACSEEK_LAZY_KV_ALLOC", 1) != 0;
  const int srcs[4] = {2, 8, 14, 20};
  for (int i = 0; i < 4; i++) {
    int r = ratio_of(srcs[i]);
    s.cap[i] = o.max_pos / r;
    s.ckv[i] = d.alloc((size_t)(s.cap[i] + kRowPad) * kD * 2, "attn.ckv", !lazy_kv_alloc);
    s.ikey[i] = d.alloc((size_t)(s.cap[i] + kRowPad) * kID * 2, "attn.ikey", !lazy_kv_alloc);
    s.cst[i] = d.alloc((size_t)2 * r * kD * 4, "attn.cstate");
  }
  if (lazy_kv_alloc) (void)reset_tail(s, 0);
  const int nmax = o.max_chunk, nq2 = std::max(8, (nmax + 1) / 2 * 2);
  const int max_blocks = (o.max_pos + kCandBS - 1) / kCandBS;
  s.mask_words = (max_blocks + 31) / 32;
  // Write-before-read scratch buffers don't need startup memset (OS zero-pages on demand, saving ~1 GiB RSS in decode).
  auto AS = [&](size_t bytes, const char* lbl) { return d.alloc(bytes, lbl, false); };
  s.chunk_kv = AS((size_t)nmax * kD * 2, "attn.chunk_kv");
  constexpr int kVMax = 8;
  const int max_splits = (kWin + kTopk + 15) / 16;
  s.part = AS((size_t)kVMax * max_splits * kH * kD * 4, "attn.part");
  s.ml = AS((size_t)kVMax * max_splits * kH * 8, "attn.ml");
  s.dec_scores = AS((size_t)kVMax * (o.max_pos + kRowPad) * 4, "attn.dec_scores");
  s.dec_bscores = AS((size_t)kVMax * (max_blocks + kRowPad) * 4, "attn.dec_bscores");
  s.topk = AS((size_t)nmax * kTopk * 4, "attn.topk");
  s.dec_hist = d.alloc((size_t)kVMax * 2 * 4096 * 4, "attn.dec_hist");
  s.dec_ctl = d.alloc((size_t)kVMax * 2 * 4 * 4, "attn.dec_ctl");
  s.dec_sel = d.alloc((size_t)kVMax * 2 * 2048 * 4, "attn.dec_sel");
  s.dec_cand = AS((size_t)kVMax * 2 * o.dec_cand_cap * 8, "attn.dec_cand");
  s.cand_list = d.alloc((size_t)8 * kCandBlocks * 4, "attn.cand_list");
  s.cand_mask = AS((size_t)std::max(8, nmax) * s.mask_words * 4, "attn.cand_mask");
  s.Qi = AS((size_t)nq2 * kIH * kID * 2, "attn.Qi");
  s.wq = AS((size_t)nq2 * kIH * 4, "attn.wq");
  s.S = AS((size_t)nmax * o.key_chunk * 4, "attn.S");
  s.BS = AS((size_t)nmax * (o.key_chunk / 8) * 4, "attn.BS");
  s.Rk = AS((size_t)nmax * kTopk * 4, "attn.Rk");
  s.Ri = AS((size_t)nmax * kTopk * 4, "attn.Ri");
  s.Rc = AS((size_t)nmax * 4, "attn.Rc");
  s.Bk = AS((size_t)nmax * kCandBlocks * 4, "attn.Bk");
  s.Bi = AS((size_t)nmax * kCandBlocks * 4, "attn.Bi");
  s.Bc = AS((size_t)nmax * 4, "attn.Bc");
  const bool batch_probes = env_int("MACSEEK_BATCH_LAYOUT_PROBES", 1) != 0;
  const bool need_pf2 = o.pf_mpp && o.pf_fold_softmax && nmax > 1;
  const bool need_idx = o.pf_score_reg;
  const int pf2_qb = std::max(1, o.pf2_qblock);
  if (batch_probes) {
    Buffer pf2_r, idx_qa, idx_kb, idx_r;
    q::MoeLayoutProbe moe_probe;
    if (need_pf2) pf2_r = d.alloc(128 * 4, "attn.chk");
    if (need_idx) {
      idx_qa = d.alloc(64 * kID * 2, "attn.chk");
      idx_kb = d.alloc(128 * kID * 2, "attn.chk");
      idx_r = d.alloc(128 * 4, "attn.chk");
    }
    {
      Enc e;
      if (need_pf2) {
        e.set_pipeline("attn_pf2_layout_check");
        e.set_buffer(0, pf2_r);
        e.dispatch_groups(1, 1, 1, 128);
      }
      if (need_idx) {
        e.set_pipeline("attn_idx_layout_check");
        e.set_buffer(0, idx_qa);
        e.set_buffer(1, idx_kb);
        e.set_buffer(2, idx_r);
        e.dispatch_groups(1, 1, 1, 128);
      }
      moe_probe = q::encode_moe_prefill_layout_probe(e);
      if (need_pf2 || need_idx || moe_probe.active) e.wait();
      else e.discard();
    }
    if (need_pf2) {
      int bad = 0;
      for (int i = 0; i < 128; i++) bad += ((const int*)pf2_r.cpu())[i];
      s.pf_fold_ok = bad == 0;
      if (bad) fprintf(stderr, "attn: pf2 cooperative-tensor layout differs from the assumed one (%d); using the 3-kernel path\n", bad);
      d.release(pf2_r);
    }
    if ((o.pf_mpp && nmax > 1) || o.dec_mpp) {
      // folded path: two scratch sets of pf2_qblock queries (software pipeline); 3-kernel path: one set of pf_qblock
      const size_t qb = s.pf_fold_ok && !o.dec_mpp ? 2 * (size_t)std::min(pf2_qb, nmax) : (size_t)std::min(o.pf_qblock, nmax);
      s.pfQ = AS(qb * kH * kD * 2, "attn.pfQ");
      if (!s.pf_fold_ok || o.dec_mpp) s.pfS = AS(qb * kH * (kWin + kTopk) * 4, "attn.pfS");
      s.pfP = AS(qb * kH * (kWin + kTopk) * 2, "attn.pfP");
      if (s.pf_fold_ok) s.pfML = AS(qb * ((kWin + kTopk) / 64) * kH * 8, "attn.pfML");
    }
    if (need_idx) {
      int bad = 0;
      for (int i = 0; i < 128; i++) bad += ((const int*)idx_r.cpu())[i];
      s.pf_score_reg_ok = bad == 0;
      if (bad) fprintf(stderr, "attn: cooperative-tensor layout differs from the assumed one (%d); using the TG-memory scorer\n", bad);
      d.release(idx_qa); d.release(idx_kb); d.release(idx_r);
    }
    if (moe_probe.active) q::finish_moe_prefill_layout_probe(moe_probe);
  } else {
    if (need_pf2) {
      Buffer r = d.alloc(128 * 4, "attn.chk");
      { Enc e; e.set_pipeline("attn_pf2_layout_check"); e.set_buffer(0, r); e.dispatch_groups(1, 1, 1, 128); e.wait(); }
      int bad = 0;
      for (int i = 0; i < 128; i++) bad += ((const int*)r.cpu())[i];
      s.pf_fold_ok = bad == 0;
      if (bad) fprintf(stderr, "attn: pf2 cooperative-tensor layout differs from the assumed one (%d); using the 3-kernel path\n", bad);
      d.release(r);
    }
    if ((o.pf_mpp && nmax > 1) || o.dec_mpp) {
      // folded path: two scratch sets of pf2_qblock queries (software pipeline); 3-kernel path: one set of pf_qblock
      const size_t qb = s.pf_fold_ok && !o.dec_mpp ? 2 * (size_t)std::min(pf2_qb, nmax) : (size_t)std::min(o.pf_qblock, nmax);
      s.pfQ = AS(qb * kH * kD * 2, "attn.pfQ");
      if (!s.pf_fold_ok || o.dec_mpp) s.pfS = AS(qb * kH * (kWin + kTopk) * 4, "attn.pfS");
      s.pfP = AS(qb * kH * (kWin + kTopk) * 2, "attn.pfP");
      if (s.pf_fold_ok) s.pfML = AS(qb * ((kWin + kTopk) / 64) * kH * 8, "attn.pfML");
    }
    if (need_idx) {  // verify the cooperative-tensor layout the register epilogue assumes
      Buffer qa = d.alloc(64 * kID * 2, "attn.chk"), kb = d.alloc(128 * kID * 2, "attn.chk"), r = d.alloc(128 * 4, "attn.chk");
      { Enc e; e.set_pipeline("attn_idx_layout_check"); e.set_buffer(0, qa); e.set_buffer(1, kb); e.set_buffer(2, r);
        e.dispatch_groups(1, 1, 1, 128); e.wait(); }
      int bad = 0;
      for (int i = 0; i < 128; i++) bad += ((const int*)r.cpu())[i];
      s.pf_score_reg_ok = bad == 0;
      if (bad) fprintf(stderr, "attn: cooperative-tensor layout differs from the assumed one (%d); using the TG-memory scorer\n", bad);
      d.release(qa); d.release(kb); d.release(r);
    }
  }
  s.ulist = AS(std::max<size_t>((size_t)(nq2 / 2) * kUnionCap * 4, (size_t)16384 * 5 + 256), "attn.ulist");
  s.ucount = AS(std::max<size_t>((size_t)(nq2 / 2) * 4, 64), "attn.ucount");
  s.dec_cnt = d.alloc(8 * 64, "attn.dec_cnt");
}

std::vector<StateSpan> persistent_state(const State& s, int pos) {
  if (pos < 0 || pos > s.opt.max_pos) return {};
  std::vector<StateSpan> v;
  v.reserve(kLayers + 12);
  auto push = [&](const Buffer& buf, size_t bytes) -> bool {
    if (bytes > buf.size) return false;
    if (bytes > 0 && !buf.buf) return false;
    v.push_back({buf, bytes});
    return true;
  };
  for (int L = 0; L < kLayers; L++) {
    if (!push(s.win[L], s.win[L].size)) return {};
  }
  const int srcs[4] = {2, 8, 14, 20};
  for (int i = 0; i < 4; i++) {
    const int r = ratio_of(srcs[i]);
    if (r <= 0) return {};
    const size_t rows = (size_t)pos / (size_t)r;
    if (!push(s.ckv[i], rows * kD * 2)) return {};
    if (!push(s.ikey[i], rows * kID * 2)) return {};
    if (!push(s.cst[i], s.cst[i].size)) return {};
  }
  return v;
}

size_t reset_tail(State& s, int pos) {
  size_t zeroed = 0;
  const int p = std::max(0, pos);
  const int srcs[4] = {2, 8, 14, 20};
  for (int i = 0; i < 4; i++) {
    const int r = ratio_of(srcs[i]);
    const size_t total_rows = (size_t)s.cap[i] + kRowPad;
    const size_t row = std::min<size_t>((size_t)p / r, (size_t)s.cap[i]);
    const size_t pad_rows = std::min<size_t>((size_t)kRowPad, total_rows - row);
    const size_t ckv_bytes = pad_rows * kD * 2;
    const size_t ikey_bytes = pad_rows * kID * 2;
    memset((char*)s.ckv[i].cpu() + row * kD * 2, 0, ckv_bytes);
    memset((char*)s.ikey[i].cpu() + row * kID * 2, 0, ikey_bytes);
    zeroed += ckv_bytes + ikey_bytes;
  }
  return zeroed;
}

size_t reset_from(State& s, int pos) {
  size_t zeroed = 0;
  const int p = std::max(0, pos);
  if (p == 0) {
    for (int L = 0; L < kLayers; L++) {
      memset(s.win[L].cpu(), 0, s.win[L].size);
      zeroed += s.win[L].size;
    }
    for (int i = 0; i < 4; i++) {
      memset(s.cst[i].cpu(), 0, s.cst[i].size);
      zeroed += s.cst[i].size;
    }
  }
  zeroed += reset_tail(s, p);
  return zeroed;
}

void reset(State& s) {
  (void)reset_from(s, 0);
}

static const Buffer& tab_of(const State& s, int L) { return ratio_of(L) ? s.rope_yarn : s.rope_plain; }

void encode_kv_window(Enc& e, State& s, int L, const Buffer& kv, const Buffer& norm_w, int start, int n) {
  static void* p_kv = Device::get().pipeline("attn_kv_window");
  KvArgs a{start, n, n == 1 ? 1 : 0, s.opt.actq ? 1 : 0};
  e.set_pipeline(p_kv);
  e.set_buffer(0, kv); e.set_buffer(1, norm_w); e.set_buffer(2, tab_of(s, L));
  e.set_buffer(3, n == 1 ? s.win[L] : s.chunk_kv); e.set_value(4, a);
  e.dispatch_groups(n, 1, 1, 128);
}

void encode_kv_window_to(Enc& e, State& s, int L, const Buffer& kv, const Buffer& norm_w, const Buffer& dst, int start, int n) {
  static void* p_kv = Device::get().pipeline("attn_kv_window");
  KvArgs a{start, n, 0, s.opt.actq ? 1 : 0};
  e.set_pipeline(p_kv);
  e.set_buffer(0, kv); e.set_buffer(1, norm_w); e.set_buffer(2, tab_of(s, L));
  e.set_buffer(3, dst); e.set_value(4, a);
  e.dispatch_groups(n, 1, 1, 128);
}

// compressor for kv-source layer L over tokens start..start+n-1 (no trailing barrier; see encode_layer)
static void compress_groups(Enc& e, State& s, int L, const LayerIO& io, int start, int n, bool& wrote_state) {
  const int r = ratio_of(L), sl = src_slot(L);
  const int j0 = start / r, j1 = (start + n) / r;
  wrote_state = false;
  if (j1 > j0) {
    static void* p_comp = Device::get().pipeline("attn_compress");
    CompArgs a{start, n, r, j0, s.opt.actq ? 1 : 0};
    e.set_pipeline(p_comp);
    e.set_buffer(0, io.c_kv); e.set_buffer(1, r > 1 ? io.c_gate : io.c_kv); e.set_buffer(2, s.cst[sl]);
    e.set_buffer(3, io.c_norm); e.set_buffer(4, io.idx_wk); e.set_buffer(5, io.idx_knorm); e.set_buffer(6, s.rope_yarn);
    e.set_buffer(7, s.ckv[sl]); e.set_buffer(8, s.ikey[sl]); e.set_value(9, a);
    e.dispatch_groups(j1 - j0, 1, 1, 256);
  }
  const int first = std::max(start, j1 * r);  // trailing tokens of an incomplete group
  if (r > 1 && first < start + n) {
    if (j1 > j0) e.barrier();  // the group kernel may still read the state slots
    static void* p_cst = Device::get().pipeline("attn_compress_state");
    StateArgs a{start, first, r};
    e.set_pipeline(p_cst);
    e.set_buffer(0, io.c_kv); e.set_buffer(1, io.c_gate); e.set_buffer(2, s.cst[sl]); e.set_value(3, a);
    e.dispatch_groups(start + n - first, 1, 1, 128);
    wrote_state = true;
  }
}

void encode_compress(Enc& e, State& s, int L, const LayerIO& io, int start, int n, bool barrier_after) {
  bool ws;
  compress_groups(e, s, L, io, start, n, ws);
  if (barrier_after) e.barrier();
}

void encode_index_decode(Enc& e, State& s, int L, const Buffer& iq, const Buffer& iw, int pos, const StageHook& hook) {
  const int r = ratio_of(L), sl = src_slot(kv_source_of(L));
  const int len = (pos + 1) / r;
  const bool lm = uses_cand(L), cs = is_cand_source(L);
  const int nblocks = (len + kCandBS - 1) / kCandBS;
  const int nvirt = lm ? std::min(nblocks, kCandBlocks) * kCandBS : len;
  if (s.opt.dec_fast_index && nvirt > 0) {
    static void* p_dec2_l = Device::get().pipeline("attn_idx_score_dec2_list");
    static void* p_dec2_l_opt = Device::get().pipeline("attn_idx_score_dec2_list_opt");
    static void* p_dec2 = Device::get().pipeline("attn_idx_score_dec2");
    static void* p_comp = Device::get().pipeline("attn_topk_compact");
    static void* p_fin = Device::get().pipeline("attn_topk_final");
    const bool use_list_opt = lm && s.opt.dec_list_opt;
    const int tpt = use_list_opt ? 8 : (lm ? 4 : 16);
    const int tiles = use_list_opt ? (nvirt + 31) / 32 : (nvirt + 63) / 64;
    IdxDec2Args a{pos, len, nvirt, s.opt.actq ? 1 : 0, tpt, cs ? 1 : 0, s.cap[sl] + kRowPad};
    e.set_pipeline(use_list_opt ? p_dec2_l_opt : (lm ? p_dec2_l : p_dec2));
    e.set_buffer(0, iq); e.set_buffer(1, iw); e.set_buffer(2, tab_of(s, L)); e.set_buffer(3, s.ikey[sl]);
    e.set_buffer(4, s.dec_scores);
    if (lm) e.set_buffer(5, s.cand_list); else e.set_buffer(5, s.dec_bscores);
    e.set_buffer(6, s.dec_hist.sub(0, 4096 * 4));
    e.set_buffer(7, s.dec_hist.sub(4096 * 4, 4096 * 4)); e.set_value(8, a);
    e.dispatch_groups((tiles + tpt - 1) / tpt, 1, 1, 128);
    e.barrier();
    const int per_tg = 4096;
    auto compact = [&](int p, const Buffer& sc, int n, int k) {
      CompactArgs c{n, k, s.opt.dec_cand_cap, per_tg};
      e.set_pipeline(p_comp);
      e.set_buffer(0, sc); e.set_buffer(1, s.dec_hist.sub((size_t)p * 4096 * 4, 4096 * 4));
      e.set_buffer(2, s.dec_ctl.sub((size_t)p * 16, 16)); e.set_buffer(3, s.dec_sel.sub((size_t)p * 2048 * 4, 2048 * 4));
      e.set_buffer(4, s.dec_cand.sub((size_t)p * s.opt.dec_cand_cap * 8, (size_t)s.opt.dec_cand_cap * 8)); e.set_value(5, c);
      e.dispatch_groups((n + per_tg - 1) / per_tg, 1, 1, 256);
    };
    auto fin = [&](int p, const Buffer& sc, int n, int k, const Buffer& out) {
      FinalArgs f{n, k, (p == 0 && lm) ? 1 : 0};
      e.set_pipeline(p_fin);
      e.set_buffer(0, sc); e.set_buffer(1, s.dec_hist.sub((size_t)p * 4096 * 4, 4096 * 4));
      e.set_buffer(2, s.dec_ctl.sub((size_t)p * 16, 16)); e.set_buffer(3, s.dec_sel.sub((size_t)p * 2048 * 4, 2048 * 4));
      e.set_buffer(4, s.dec_cand.sub((size_t)p * s.opt.dec_cand_cap * 8, (size_t)s.opt.dec_cand_cap * 8));
      e.set_buffer(5, s.cand_list); e.set_buffer(6, out); e.set_value(7, f);
      e.dispatch_groups(1, 1, 1, 1024);
    };
    compact(0, s.dec_scores, nvirt, kTopk);
    if (cs) compact(1, s.dec_bscores, nblocks, kCandBlocks);
    if (hook) hook(0);
    e.barrier();
    fin(0, s.dec_scores, nvirt, kTopk, s.topk);
    if (cs) fin(1, s.dec_bscores, nblocks, kCandBlocks, s.cand_list);
    if (hook) hook(1);
    e.barrier();
    return;
  }
  if (nvirt > 0) {
    const int tpt = 16;
    IdxDecArgs a{pos, len, nvirt, lm ? 1 : 0, s.opt.actq ? 1 : 0, tpt, cs ? 1 : 0};
    int tiles = (nvirt + 63) / 64;
    e.set_pipeline("attn_idx_score_dec");
    e.set_buffer(0, iq); e.set_buffer(1, iw); e.set_buffer(2, tab_of(s, L)); e.set_buffer(3, s.ikey[sl]);
    e.set_buffer(4, s.cand_list); e.set_buffer(5, s.dec_scores); e.set_buffer(6, s.dec_bscores); e.set_value(7, a);
    e.dispatch_groups((tiles + tpt - 1) / tpt, 1, 1, 128);
    e.barrier();
  }
  {
    TopkArgs a{nvirt, kTopk, lm ? 1 : 0};
    e.set_pipeline("attn_topk_dec");
    e.set_buffer(0, s.dec_scores); e.set_buffer(1, s.cand_list); e.set_buffer(2, s.topk); e.set_value(3, a);
    e.dispatch_groups(1, 1, 1, 1024);
  }
  if (cs) {
    TopkArgs a{nblocks, kCandBlocks, 0};
    e.set_pipeline("attn_topk_dec");
    e.set_buffer(0, s.dec_bscores); e.set_buffer(1, s.cand_list); e.set_buffer(2, s.cand_list); e.set_value(3, a);
    e.dispatch_groups(1, 1, 1, 1024);
  }
  e.barrier();
}

void encode_index_verify(Enc& e, State& s, int L, const Buffer& iq, const Buffer& iw, int start, int n) {
  const int r = ratio_of(L), sl = src_slot(kv_source_of(L));
  const bool lm = uses_cand(L), cs = is_cand_source(L);
  static void* p_dec2_l = Device::get().pipeline("attn_idx_score_dec2_list");
  static void* p_dec2_l_opt = Device::get().pipeline("attn_idx_score_dec2_list_opt");
  static void* p_dec2 = Device::get().pipeline("attn_idx_score_dec2");
  static void* p_dec2_n = Device::get().pipeline("attn_idx_score_dec2_n");
  static void* p_dec2_ln = Device::get().pipeline("attn_idx_score_dec2_list_n");
  static void* p_union_n = Device::get().pipeline("attn_dec_cand_union_n");
  static void* p_comp_u = Device::get().pipeline("attn_topk_compact_u");
  static void* p_fin_u = Device::get().pipeline("attn_topk_final_u");
  static void* p_qprep = Device::get().pipeline("attn_idx_qprep");
  static void* p_comp = Device::get().pipeline("attn_topk_compact");
  static void* p_fin = Device::get().pipeline("attn_topk_final");
  const size_t sc_stride = (size_t)(s.opt.max_pos + kRowPad) * 4;
  const int max_blocks = (s.opt.max_pos + kCandBS - 1) / kCandBS;
  const size_t bsc_stride = (size_t)(max_blocks + kRowPad) * 4;
  const size_t hist_stride = (size_t)2 * 4096 * 4;
  const size_t ctl_stride = (size_t)2 * 4 * 4;
  const size_t sel_stride = (size_t)2 * 2048 * 4;
  const size_t cand_stride = (size_t)2 * s.opt.dec_cand_cap * 8;
  const int len0 = (start + 1) / r;
  if (s.opt.dec_fast_index && len0 > 0 && n <= 8) {
    // Batched candidate-list path (layers 24, 28, 32, 36): union cand_list[0..n-1] ONCE at L24, then gather each
    // 64-key union tile ONCE into Kg for all n tokens + 2D compact/final (3-4x less DRAM, 0-ULP bit-exact!).
    static const bool batch_list = env_int("MACSEEK_VERIFY_BATCH_LIST", 1) != 0;
    if (lm && batch_list && n >= 2) {
      const int len_max = (start + n) / r;
      const int nblocks_max = (len_max + kCandBS - 1) / kCandBS;
      const int cap = std::min(n * kCandBlocks, nblocks_max);
      const Buffer utmask = s.ulist.sub((size_t)cap * 4, (size_t)cap + 64);
      IdxQArgs qa{start, n, s.opt.actq ? 1 : 0};
      e.set_pipeline(p_qprep);
      e.set_buffer(0, iq); e.set_buffer(1, iw); e.set_buffer(2, tab_of(s, L));
      e.set_buffer(3, s.Qi); e.set_buffer(4, s.wq); e.set_value(5, qa);
      e.dispatch_groups(n, 1, 1, 128);
      const int tpt = (int)env_int("MACSEEK_VERIFY_LIST_TPT", 4);
      const int per_tg = 4096;
      if (L == 24) {
        DecUnionArgs ua{n, (nblocks_max + 31) / 32, cap, tpt, per_tg};
        e.set_pipeline(p_union_n);
        e.set_buffer(0, s.cand_list); e.set_buffer(1, s.cand_mask);
        e.set_buffer(2, s.ulist); e.set_buffer(3, utmask);
        e.set_buffer(4, s.ucount); e.set_value(5, ua);
        e.dispatch_groups(1, 1, 1, 1024);
      }
      e.barrier();
      const int nvirt_cap = cap * kCandBS;
      const int nq2 = std::max(8, (s.opt.max_chunk + 1) / 2 * 2);
      IdxDec2NArgs a{start, n, r, nvirt_cap, tpt, 0, s.cap[sl] + kRowPad, nq2 * kIH,
                     (int)(sc_stride / 4), (int)(bsc_stride / 4)};
      e.set_pipeline(p_dec2_ln);
      e.set_buffer(0, s.Qi); e.set_buffer(1, s.wq); e.set_buffer(2, s.ikey[sl]);
      e.set_buffer(3, s.dec_scores); e.set_buffer(4, s.ulist); e.set_buffer(5, utmask);
      e.set_buffer(6, s.ucount); e.set_buffer(7, s.dec_hist); e.set_value(8, a);
      e.dispatch_indirect(s.ucount, 16, 128);
      e.barrier();
      CompactUArgs cu{kTopk, s.opt.dec_cand_cap, per_tg, (int)(sc_stride / 4), 2 * s.opt.dec_cand_cap, start, r, 0};
      e.set_pipeline(p_comp_u);
      e.set_buffer(0, s.dec_scores); e.set_buffer(1, s.dec_hist);
      e.set_buffer(2, s.dec_ctl); e.set_buffer(3, s.dec_sel);
      e.set_buffer(4, s.dec_cand); e.set_buffer(5, s.ucount); e.set_value(6, cu);
      e.dispatch_indirect(s.ucount, 32, 256);
      e.barrier();
      FinalUArgs fu{kTopk, (int)(sc_stride / 4), 2 * s.opt.dec_cand_cap, start, r, 0};
      e.set_pipeline(p_fin_u);
      e.set_buffer(0, s.dec_scores); e.set_buffer(1, s.dec_hist);
      e.set_buffer(2, s.dec_ctl); e.set_buffer(3, s.dec_sel);
      e.set_buffer(4, s.dec_cand); e.set_buffer(5, s.ulist);
      e.set_buffer(6, s.ucount); e.set_buffer(7, s.topk); e.set_value(8, fu);
      e.dispatch_groups(n, 1, 1, 1024);
      e.barrier();
      return;
    }
    // Stage 1: score all n tokens concurrently. On full-scan layers (2, 8, 14, 20), use batched attn_idx_score_dec2_n
    // which reads each 64-key tile of ikey ONCE into TG memory for all n tokens (4x-8x less DRAM traffic, 0-ULP exact!).
    static const bool batch_idx = env_int("MACSEEK_VERIFY_BATCH_IDX", 1) != 0;
    if (!lm && batch_idx && n >= 2) {
      IdxQArgs qa{start, n, s.opt.actq ? 1 : 0};
      e.set_pipeline(p_qprep);
      e.set_buffer(0, iq); e.set_buffer(1, iw); e.set_buffer(2, tab_of(s, L));
      e.set_buffer(3, s.Qi); e.set_buffer(4, s.wq); e.set_value(5, qa);
      e.dispatch_groups(n, 1, 1, 128);
      e.barrier();
      const int nvirt_max = (start + n) / r;
      const int nblocks_max = (nvirt_max + kCandBS - 1) / kCandBS;
      const int tpt = (int)env_int("MACSEEK_VERIFY_IDX_TPT", 4);
      const int tiles = (nvirt_max + 63) / 64;
      const int nq2 = std::max(8, (s.opt.max_chunk + 1) / 2 * 2);
      IdxDec2NArgs a{start, n, r, nvirt_max, tpt, cs ? 1 : 0, s.cap[sl] + kRowPad, nq2 * kIH,
                     (int)(sc_stride / 4), (int)(bsc_stride / 4)};
      e.set_pipeline(p_dec2_n);
      e.set_buffer(0, s.Qi); e.set_buffer(1, s.wq); e.set_buffer(2, s.ikey[sl]);
      e.set_buffer(3, s.dec_scores); e.set_buffer(4, s.dec_bscores);
      e.set_buffer(5, s.dec_hist); e.set_value(6, a);
      e.dispatch_groups((tiles + tpt - 1) / tpt, 1, 1, 128);
      e.barrier();
      // Stage 2 & 3 (2D batched across all n tokens — eliminates 16-36 per-token dispatches/step!)
      const int per_tg = 4096;
      CompactUArgs cu0{kTopk, s.opt.dec_cand_cap, per_tg, (int)(sc_stride / 4), 2 * s.opt.dec_cand_cap, start, r, 1};
      e.set_pipeline(p_comp_u);
      e.set_buffer(0, s.dec_scores); e.set_buffer(1, s.dec_hist);
      e.set_buffer(2, s.dec_ctl); e.set_buffer(3, s.dec_sel);
      e.set_buffer(4, s.dec_cand); e.set_buffer(5, s.ucount); e.set_value(6, cu0);
      e.dispatch_groups((nvirt_max + per_tg - 1) / per_tg, n, 1, 256);
      if (cs) {
        CompactUArgs cu1{kCandBlocks, s.opt.dec_cand_cap, per_tg, (int)(bsc_stride / 4), 2 * s.opt.dec_cand_cap, start, r, 2};
        e.set_buffer(0, s.dec_bscores); e.set_value(6, cu1);
        e.dispatch_groups((nblocks_max + per_tg - 1) / per_tg, n, 1, 256);
      }
      e.barrier();
      FinalUArgs fu0{kTopk, (int)(sc_stride / 4), 2 * s.opt.dec_cand_cap, start, r, 1};
      e.set_pipeline(p_fin_u);
      e.set_buffer(0, s.dec_scores); e.set_buffer(1, s.dec_hist);
      e.set_buffer(2, s.dec_ctl); e.set_buffer(3, s.dec_sel);
      e.set_buffer(4, s.dec_cand); e.set_buffer(5, s.ulist);
      e.set_buffer(6, s.ucount); e.set_buffer(7, s.topk); e.set_value(8, fu0);
      e.dispatch_groups(n, 1, 1, 1024);
      if (cs) {
        FinalUArgs fu1{kCandBlocks, (int)(bsc_stride / 4), 2 * s.opt.dec_cand_cap, start, r, 2};
        e.set_buffer(0, s.dec_bscores); e.set_buffer(7, s.cand_list); e.set_value(8, fu1);
        e.dispatch_groups(n, 1, 1, 1024);
      }
      e.barrier();
      return;
    } else {
      const bool use_list_opt = lm && s.opt.dec_list_opt;
      for (int t = 0; t < n; t++) {
        const int pos = start + t;
        const int len = (pos + 1) / r;
        const int nblocks = (len + kCandBS - 1) / kCandBS;
        const int nvirt = lm ? std::min(nblocks, kCandBlocks) * kCandBS : len;
        const int tpt = use_list_opt ? 8 : (lm ? 4 : 16);
        const int tiles = use_list_opt ? (nvirt + 31) / 32 : (nvirt + 63) / 64;
        const Buffer iq_t = iq.sub((size_t)t * kIH * kID * 4, (size_t)kIH * kID * 4);
        const Buffer iw_t = iw.sub((size_t)t * kIH * 4, (size_t)kIH * 4);
        const Buffer cand_t = s.cand_list.sub((size_t)t * kCandBlocks * 4, (size_t)kCandBlocks * 4);
        const Buffer sc_t = s.dec_scores.sub((size_t)t * sc_stride, sc_stride);
        const Buffer bsc_t = s.dec_bscores.sub((size_t)t * bsc_stride, bsc_stride);
        const Buffer h_t = s.dec_hist.sub((size_t)t * hist_stride, hist_stride);
        IdxDec2Args a{pos, len, nvirt, s.opt.actq ? 1 : 0, tpt, cs ? 1 : 0, s.cap[sl] + kRowPad};
        e.set_pipeline(use_list_opt ? p_dec2_l_opt : (lm ? p_dec2_l : p_dec2));
        e.set_buffer(0, iq_t); e.set_buffer(1, iw_t); e.set_buffer(2, tab_of(s, L)); e.set_buffer(3, s.ikey[sl]);
        e.set_buffer(4, sc_t);
        if (lm) e.set_buffer(5, cand_t); else e.set_buffer(5, bsc_t);
        e.set_buffer(6, h_t.sub(0, 4096 * 4));
        e.set_buffer(7, h_t.sub(4096 * 4, 4096 * 4)); e.set_value(8, a);
        e.dispatch_groups((tiles + tpt - 1) / tpt, 1, 1, 128);
      }
    }
    e.barrier();
    // Stage 2: compact all n tokens concurrently.
    const int per_tg = 4096;
    for (int t = 0; t < n; t++) {
      const int pos = start + t;
      const int len = (pos + 1) / r;
      const int nblocks = (len + kCandBS - 1) / kCandBS;
      const int nvirt = lm ? std::min(nblocks, kCandBlocks) * kCandBS : len;
      const Buffer sc_t = s.dec_scores.sub((size_t)t * sc_stride, sc_stride);
      const Buffer bsc_t = s.dec_bscores.sub((size_t)t * bsc_stride, bsc_stride);
      const Buffer h_t = s.dec_hist.sub((size_t)t * hist_stride, hist_stride);
      const Buffer ctl_t = s.dec_ctl.sub((size_t)t * ctl_stride, ctl_stride);
      const Buffer sel_t = s.dec_sel.sub((size_t)t * sel_stride, sel_stride);
      const Buffer cnd_t = s.dec_cand.sub((size_t)t * cand_stride, cand_stride);
      auto compact = [&](int p, const Buffer& sc, int nn, int k) {
        CompactArgs c{nn, k, s.opt.dec_cand_cap, per_tg};
        e.set_pipeline(p_comp);
        e.set_buffer(0, sc); e.set_buffer(1, h_t.sub((size_t)p * 4096 * 4, 4096 * 4));
        e.set_buffer(2, ctl_t.sub((size_t)p * 16, 16)); e.set_buffer(3, sel_t.sub((size_t)p * 2048 * 4, 2048 * 4));
        e.set_buffer(4, cnd_t.sub((size_t)p * s.opt.dec_cand_cap * 8, (size_t)s.opt.dec_cand_cap * 8)); e.set_value(5, c);
        e.dispatch_groups((nn + per_tg - 1) / per_tg, 1, 1, 256);
      };
      compact(0, sc_t, nvirt, kTopk);
      if (cs) compact(1, bsc_t, nblocks, kCandBlocks);
    }
    e.barrier();
    // Stage 3: final top-k selection for all n tokens concurrently on n GPU cores.
    for (int t = 0; t < n; t++) {
      const int pos = start + t;
      const int len = (pos + 1) / r;
      const int nblocks = (len + kCandBS - 1) / kCandBS;
      const int nvirt = lm ? std::min(nblocks, kCandBlocks) * kCandBS : len;
      const Buffer topk_t = s.topk.sub((size_t)t * kTopk * 4, (size_t)kTopk * 4);
      const Buffer cand_t = s.cand_list.sub((size_t)t * kCandBlocks * 4, (size_t)kCandBlocks * 4);
      const Buffer sc_t = s.dec_scores.sub((size_t)t * sc_stride, sc_stride);
      const Buffer bsc_t = s.dec_bscores.sub((size_t)t * bsc_stride, bsc_stride);
      const Buffer h_t = s.dec_hist.sub((size_t)t * hist_stride, hist_stride);
      const Buffer ctl_t = s.dec_ctl.sub((size_t)t * ctl_stride, ctl_stride);
      const Buffer sel_t = s.dec_sel.sub((size_t)t * sel_stride, sel_stride);
      const Buffer cnd_t = s.dec_cand.sub((size_t)t * cand_stride, cand_stride);
      auto fin = [&](int p, const Buffer& sc, int nn, int k, const Buffer& out) {
        FinalArgs f{nn, k, (p == 0 && lm) ? 1 : 0};
        e.set_pipeline(p_fin);
        e.set_buffer(0, sc); e.set_buffer(1, h_t.sub((size_t)p * 4096 * 4, 4096 * 4));
        e.set_buffer(2, ctl_t.sub((size_t)p * 16, 16)); e.set_buffer(3, sel_t.sub((size_t)p * 2048 * 4, 2048 * 4));
        e.set_buffer(4, cnd_t.sub((size_t)p * s.opt.dec_cand_cap * 8, (size_t)s.opt.dec_cand_cap * 8));
        e.set_buffer(5, cand_t); e.set_buffer(6, out); e.set_value(7, f);
        e.dispatch_groups(1, 1, 1, 1024);
      };
      fin(0, sc_t, nvirt, kTopk, topk_t);
      if (cs) fin(1, bsc_t, nblocks, kCandBlocks, cand_t);
    }
    e.barrier();
    return;
  }
  for (int t = 0; t < n; t++) {
    const int pos = start + t;
    const int len = (pos + 1) / r;
    const int nblocks = (len + kCandBS - 1) / kCandBS;
    const int nvirt = lm ? std::min(nblocks, kCandBlocks) * kCandBS : len;
    const Buffer iq_t = iq.sub((size_t)t * kIH * kID * 4, (size_t)kIH * kID * 4);
    const Buffer iw_t = iw.sub((size_t)t * kIH * 4, (size_t)kIH * 4);
    const Buffer topk_t = s.topk.sub((size_t)t * kTopk * 4, (size_t)kTopk * 4);
    const Buffer cand_t = s.cand_list.sub((size_t)t * kCandBlocks * 4, (size_t)kCandBlocks * 4);
    if (nvirt > 0) {
      const int tpt = 16;
      IdxDecArgs a{pos, len, nvirt, lm ? 1 : 0, s.opt.actq ? 1 : 0, tpt, cs ? 1 : 0};
      int tiles = (nvirt + 63) / 64;
      e.set_pipeline("attn_idx_score_dec");
      e.set_buffer(0, iq_t); e.set_buffer(1, iw_t); e.set_buffer(2, tab_of(s, L)); e.set_buffer(3, s.ikey[sl]);
      e.set_buffer(4, cand_t); e.set_buffer(5, s.dec_scores); e.set_buffer(6, s.dec_bscores); e.set_value(7, a);
      e.dispatch_groups((tiles + tpt - 1) / tpt, 1, 1, 128);
      e.barrier();
    }
    {
      TopkArgs a{nvirt, kTopk, lm ? 1 : 0};
      e.set_pipeline("attn_topk_dec");
      e.set_buffer(0, s.dec_scores); e.set_buffer(1, cand_t); e.set_buffer(2, topk_t); e.set_value(3, a);
      e.dispatch_groups(1, 1, 1, 1024);
    }
    if (cs) {
      TopkArgs a{nblocks, kCandBlocks, 0};
      e.set_pipeline("attn_topk_dec");
      e.set_buffer(0, s.dec_bscores); e.set_buffer(1, cand_t); e.set_buffer(2, cand_t); e.set_value(3, a);
      e.dispatch_groups(1, 1, 1, 1024);
    }
    e.barrier();
  }
}

void encode_index_prefill(Enc& e, State& s, int L, const Buffer& iq, const Buffer& iw, int start, int n) {
  const int r = ratio_of(L), sl = src_slot(kv_source_of(L));
  const bool um = uses_cand(L), cs = is_cand_source(L);
  const int len_max = (start + n) / r;
  const int KC = s.opt.key_chunk;
  {
    IdxQArgs a{start, n, s.opt.actq ? 1 : 0};
    e.set_pipeline("attn_idx_qprep");
    e.set_buffer(0, iq); e.set_buffer(1, iw); e.set_buffer(2, tab_of(s, L)); e.set_buffer(3, s.Qi);
    e.set_buffer(4, s.wq); e.set_value(5, a);
    e.dispatch_groups(n, 1, 1, 128);
    e.barrier();
  }
  auto merge = [&](const Buffer& src, const Buffer& k_, const Buffer& i_, const Buffer& c_, int k, int cnt, int ld, int base, int first) {
    MergeArgs a{n, k, cnt, ld, base, first};
    e.set_pipeline(use_pf_merge_filter(s.opt, k) ? "attn_topk_merge_f" : "attn_topk_merge");
    e.set_buffer(0, src); e.set_buffer(1, k_); e.set_buffer(2, i_); e.set_buffer(3, c_); e.set_value(4, a);
    e.dispatch_groups(n, 1, 1, 1024);
  };
  if (len_max == 0) {
    merge(s.S, s.Rk, s.Ri, s.Rc, kTopk, 0, KC, 0, 1);
    if (cs) merge(s.BS, s.Bk, s.Bi, s.Bc, kCandBlocks, 0, KC / 8, 0, 1);
    e.barrier();
  }
  // Query blocking: the score/merge chain of each key chunk runs per block of QBQ queries, two blocks in flight
  // (stage t: one block's scorer, the other block's merge, no barrier between them), so each block's score rows S/BS
  // stay SLC-resident when its merge reads them. Candidate-union layers use pf_idx_qblock; dense layers use
  // pf_dense_qblock when pf_idx_opt is enabled (0: whole chunk at once).
  const int QBQ = effective_pf_idx_qblock(s.opt, um, n);
  const int nblk = (n + QBQ - 1) / QBQ;
  auto run_blocks = [&](int nch, auto&& score, auto&& mrg) {
    auto step = [&](int b, int t) { if (t & 1) mrg(b, t >> 1); else score(b, t >> 1); };
    if (nblk == 1) { for (int t = 0; t < 2 * nch; t++) { step(0, t); e.barrier(); } return; }
    for (int b0 = 0; b0 < nblk; b0 += 2) {
      const int b1 = b0 + 1 < nblk ? b0 + 1 : -1;
      for (int t = 0; t < 2 * nch + (b1 >= 0 ? 1 : 0); t++) {
        if (t < 2 * nch) step(b0, t);
        if (b1 >= 0 && t >= 1) step(b1, t - 1);
        e.barrier();
      }
    }
  };
  auto qoff = [&](int b) { return b * QBQ; };
  auto qcnt = [&](int b) { return std::min(QBQ, n - b * QBQ); };
  if (um && s.opt.pf_cand_union && len_max > 0) {
    const int ntiles = (n + 1) / 2;
    {
      UnionArgs a{n, s.mask_words, kUnionCap};
      e.set_pipeline("attn_cand_union");
      e.set_buffer(0, s.cand_mask); e.set_buffer(1, s.ulist); e.set_buffer(2, s.ucount); e.set_value(3, a);
      e.dispatch_groups(ntiles, 1, 1, 1024);
      e.barrier();
    }
    const int nv_max = std::min(kUnionCap, (len_max + kCandBS - 1) / kCandBS) * kCandBS;
    const int nch = (nv_max + KC - 1) / KC;
    auto score = [&](int b, int ch) {
      const int q0 = qoff(b), nb = qcnt(b), kc0 = ch * KC, c = std::min(KC, nv_max - kc0), nt = (nb + 1) / 2;
      IdxPfListArgs a{start + q0, nb, r, kc0, c, KC, s.mask_words, kUnionCap, nt * 64};
      e.set_pipeline(s.pf_score_reg_ok ? "attn_idx_score_pf_list2" : "attn_idx_score_pf_list");
      e.set_buffer(0, s.Qi.sub((size_t)q0 * kIH * kID * 2, (size_t)nt * 2 * kIH * kID * 2));
      e.set_buffer(1, s.wq.sub((size_t)q0 * kIH * 4, (size_t)nb * kIH * 4)); e.set_buffer(2, s.ikey[sl]);
      e.set_buffer(3, s.S.sub((size_t)q0 * KC * 4, (size_t)nb * KC * 4));
      e.set_buffer(4, s.cand_mask.sub((size_t)q0 * s.mask_words * 4, (size_t)nb * s.mask_words * 4));
      e.set_buffer(5, s.ulist.sub((size_t)(q0 / 2) * kUnionCap * 4, (size_t)nt * kUnionCap * 4));
      e.set_buffer(6, s.ucount.sub((size_t)(q0 / 2) * 4, (size_t)nt * 4)); e.set_value(7, a);
      e.dispatch_groups((c + 63) / 64, nt, 1, 128);
    };
    auto mrg = [&](int b, int ch) {
      const int q0 = qoff(b), nb = qcnt(b), kc0 = ch * KC, c = std::min(KC, nv_max - kc0), nt = (nb + 1) / 2;
      MergeListArgs m{nb, kTopk, c, KC, kc0, kc0 == 0, kUnionCap};
      e.set_pipeline(s.opt.pf_merge_filter ? "attn_topk_merge_list_f" : "attn_topk_merge_list");
      e.set_buffer(0, s.S.sub((size_t)q0 * KC * 4, (size_t)nb * KC * 4));
      e.set_buffer(1, s.Rk.sub((size_t)q0 * kTopk * 4, (size_t)nb * kTopk * 4));
      e.set_buffer(2, s.Ri.sub((size_t)q0 * kTopk * 4, (size_t)nb * kTopk * 4));
      e.set_buffer(3, s.Rc.sub((size_t)q0 * 4, (size_t)nb * 4));
      e.set_buffer(4, s.ulist.sub((size_t)(q0 / 2) * kUnionCap * 4, (size_t)nt * kUnionCap * 4));
      e.set_buffer(5, s.ucount.sub((size_t)(q0 / 2) * 4, (size_t)nt * 4)); e.set_value(6, m);
      e.dispatch_groups(nb, 1, 1, 1024);
    };
    run_blocks(nch, score, mrg);
  }
  if (!(um && s.opt.pf_cand_union) && len_max > 0) {
    const int nch = (len_max + KC - 1) / KC;
    auto score = [&](int b, int ch) {
      const int q0 = qoff(b), nb = qcnt(b), kc0 = ch * KC, c = std::min(KC, len_max - kc0), nt = (nb + 1) / 2;
      IdxPfArgs a{start + q0, nb, r, kc0, c, KC, um ? 1 : 0, s.mask_words, cs ? 1 : 0, s.cap[sl] + kRowPad, nt * 64,
                  s.opt.pf_idx_opt ? 1 : 0};
      e.set_pipeline(s.pf_score_reg_ok ? "attn_idx_score_pf2" : "attn_idx_score_pf");
      e.set_buffer(0, s.Qi.sub((size_t)q0 * kIH * kID * 2, (size_t)nt * 2 * kIH * kID * 2));
      e.set_buffer(1, s.wq.sub((size_t)q0 * kIH * 4, (size_t)nb * kIH * 4)); e.set_buffer(2, s.ikey[sl]);
      e.set_buffer(3, s.S.sub((size_t)q0 * KC * 4, (size_t)nb * KC * 4));
      e.set_buffer(4, s.cand_mask.sub((size_t)q0 * s.mask_words * 4, (size_t)nb * s.mask_words * 4));
      e.set_buffer(5, s.BS.sub((size_t)q0 * (KC / 8) * 4, (size_t)nb * (KC / 8) * 4)); e.set_value(6, a);
      e.dispatch_groups((c + 127) / 128, nt, 1, 128);
    };
    auto mrg1 = [&](const Buffer& src, const Buffer& k_, const Buffer& i_, const Buffer& c_, int k, int b, int cnt, int ld,
                    int base, int first) {
      const int q0 = qoff(b), nb = qcnt(b);
      MergeArgs a{nb, k, cnt, ld, base, first};
      e.set_pipeline(use_pf_merge_filter(s.opt, k) ? "attn_topk_merge_f" : "attn_topk_merge");
      e.set_buffer(0, src.sub((size_t)q0 * ld * 4, (size_t)nb * ld * 4));
      e.set_buffer(1, k_.sub((size_t)q0 * k * 4, (size_t)nb * k * 4)); e.set_buffer(2, i_.sub((size_t)q0 * k * 4, (size_t)nb * k * 4));
      e.set_buffer(3, c_.sub((size_t)q0 * 4, (size_t)nb * 4)); e.set_value(4, a);
      e.dispatch_groups(nb, 1, 1, 1024);
    };
    auto mrg = [&](int b, int ch) {
      const int kc0 = ch * KC, c = std::min(KC, len_max - kc0);
      mrg1(s.S, s.Rk, s.Ri, s.Rc, kTopk, b, c, KC, kc0, kc0 == 0);
      if (cs) mrg1(s.BS, s.Bk, s.Bi, s.Bc, kCandBlocks, b, (c + 7) / 8, KC / 8, kc0 / 8, kc0 == 0);
    };
    run_blocks(nch, score, mrg);
  }
  {
    FinArgs a{kTopk, 0, s.mask_words};
    e.set_pipeline("attn_topk_finalize");
    e.set_buffer(0, s.Ri); e.set_buffer(1, s.Rc); e.set_buffer(2, s.topk); e.set_buffer(3, s.cand_mask); e.set_value(4, a);
    e.dispatch_groups(n, 1, 1, 1024);
  }
  if (cs) {
    FinArgs a{kCandBlocks, 1, s.mask_words};
    e.set_pipeline("attn_topk_finalize");
    e.set_buffer(0, s.Bi); e.set_buffer(1, s.Bc); e.set_buffer(2, s.topk); e.set_buffer(3, s.cand_mask); e.set_value(4, a);
    e.dispatch_groups(n, 1, 1, 1024);
  }
  e.barrier();
}

void encode_sparse(Enc& e, State& s, int L, const Buffer& q, const Buffer& sinks, const Buffer& out, int start, int n,
                   bool fused_combine, const StageHook& hook, bool out_f16) {
  const int r = ratio_of(L);
  const int ntop = r ? kTopk : 0;
  const int R = kWin + ntop;
  const Buffer& ckv = r ? s.ckv[src_slot(kv_source_of(L))] : s.win[L];
  if (n == 1 && !(s.opt.dec_mpp && s.pfQ)) {
    static void* p_sp_h8 = Device::get().pipeline("attn_sparse_h8");
    static void* p_sp_h8_p = Device::get().pipeline("attn_sparse_h8_packed");
    static void* p_sp_h16 = Device::get().pipeline("attn_sparse_h16");
    static void* p_sp_lc8 = Device::get().pipeline("attn_sparse_lc_h8");
    static void* p_sp_lc8_p = Device::get().pipeline("attn_sparse_lc_h8_packed");
    static void* p_sp_lc16 = Device::get().pipeline("attn_sparse_lc_h16");
    static void* p_comb = Device::get().pipeline("attn_sparse_combine");
    const int rps = std::max(16, s.opt.dec_rows_split / 16 * 16);
    const int splits = (R + rps - 1) / rps;
    SparseArgs a{start, 1, start + 1, ntop, splits, rps, 1.0f / std::sqrt((float)kD)};
    const int hg = s.opt.dec_heads_tg == 16 ? 16 : 8;
    const bool lc = fused_combine && splits > 1;
    const bool packed = hg == 8 && s.opt.dec_sparse_packed;
    e.set_pipeline(lc ? (hg == 16 ? p_sp_lc16 : (packed ? p_sp_lc8_p : p_sp_lc8))
                      : (hg == 16 ? p_sp_h16 : (packed ? p_sp_h8_p : p_sp_h8)));
    e.set_buffer(0, q); e.set_buffer(1, s.win[L]); e.set_buffer(2, s.win[L]); e.set_buffer(3, ckv);
    e.set_buffer(4, s.topk); e.set_buffer(5, sinks); e.set_buffer(6, tab_of(s, L)); e.set_buffer(7, out);
    e.set_buffer(8, s.part); e.set_buffer(9, s.ml); e.set_value(10, a);
    if (lc) e.set_buffer(11, s.dec_cnt);
    e.dispatch_groups(kH / hg, splits, 1, hg == 16 ? 256 : 128);
    if (hook) hook(2);
    if (lc) { e.barrier(); return; }
    e.barrier();
    CombArgs c{start, splits};
    e.set_pipeline(p_comb);
    e.set_buffer(0, s.part); e.set_buffer(1, s.ml); e.set_buffer(2, sinks); e.set_buffer(3, tab_of(s, L));
    e.set_buffer(4, out); e.set_value(5, c);
    e.dispatch_groups(kH, 1, 1, 128);
    if (hook) hook(3);
  } else if (pf_folded_active(s, n)) {
    // Folded two-pass attention, software-pipelined over query blocks of QB: stage j dispatches qprep(j),
    // scores(j-1), pv(j-2) with no barrier between them (they touch disjoint scratch sets j%2 / (j-1)%2), one barrier
    // per stage. Small blocks keep a block's gathered rows, P and Qh cache-resident between the two passes.
    const int QB = std::min(std::max(1, s.opt.pf2_qblock), s.opt.max_chunk), nblk = (n + QB - 1) / QB;
    const size_t qsz = (size_t)QB * kH * kD * 2, psz = (size_t)QB * kH * R * 2, msz = (size_t)QB * (R / 64) * kH * 8;
    const char* scores_fn = s.opt.pf2_packed ? "attn_pf2_scores_packed" : "attn_pf2_scores";
    const char* pv_fn = out_f16
                            ? (s.opt.pf2_packed ? "attn_pf2_pv_packed_f16" : "attn_pf2_pv_f16")
                            : (s.opt.pf2_packed ? "attn_pf2_pv_packed" : "attn_pf2_pv");
    auto args = [&](int b) {
      const int q0 = b * QB;
      return PfArgs{start + q0, std::min(QB, n - q0), q0, start, ntop, R, 1.0f / std::sqrt((float)kD)};
    };
    for (int j = 0; j < nblk + 2; j++) {
      if (j < nblk) {
        PfArgs a = args(j);
        e.set_pipeline("attn_pf_qprep");
        e.set_buffer(0, q); e.set_buffer(1, tab_of(s, L)); e.set_buffer(2, s.pfQ.sub((j & 1) * qsz, qsz)); e.set_value(3, a);
        e.dispatch_groups(a.nq, 1, 1, 128);
      }
      if (j >= 1 && j - 1 < nblk) {
        const int b = j - 1;
        PfArgs a = args(b);
        e.set_pipeline(scores_fn);
        e.set_buffer(0, s.pfQ.sub((b & 1) * qsz, qsz)); e.set_buffer(1, s.win[L]); e.set_buffer(2, s.chunk_kv); e.set_buffer(3, ckv);
        e.set_buffer(4, s.topk); e.set_buffer(5, s.pfP.sub((b & 1) * psz, psz)); e.set_buffer(6, s.pfML.sub((b & 1) * msz, msz));
        e.set_value(7, a);
        e.dispatch_groups(R / 64, a.nq, 1, 128);
      }
      if (j >= 2) {
        const int b = j - 2;
        PfArgs a = args(b);
        e.set_pipeline(pv_fn);
        e.set_buffer(0, s.pfP.sub((b & 1) * psz, psz)); e.set_buffer(1, s.win[L]); e.set_buffer(2, s.chunk_kv); e.set_buffer(3, ckv);
        e.set_buffer(4, s.topk); e.set_buffer(5, tab_of(s, L)); e.set_buffer(6, out); e.set_buffer(7, s.pfML.sub((b & 1) * msz, msz));
        e.set_buffer(8, sinks); e.set_value(9, a);
        e.dispatch_groups(kD / 64, a.nq, 1, 128);
      }
      e.barrier();
    }
  } else if (s.opt.pf_mpp && s.pfQ) {
    const int QB = std::min(s.opt.pf_qblock, s.opt.max_chunk);
    for (int q0 = 0; q0 < n; q0 += QB) {
      const int nb = std::min(QB, n - q0);
      PfArgs a{start + q0, nb, q0, start, ntop, R, 1.0f / std::sqrt((float)kD)};
      e.set_pipeline("attn_pf_qprep");
      e.set_buffer(0, q); e.set_buffer(1, tab_of(s, L)); e.set_buffer(2, s.pfQ); e.set_value(3, a);
      e.dispatch_groups(nb, 1, 1, 128);
      e.barrier();
      e.set_pipeline("attn_pf_scores");
      e.set_buffer(0, s.pfQ); e.set_buffer(1, s.win[L]); e.set_buffer(2, s.chunk_kv); e.set_buffer(3, ckv);
      e.set_buffer(4, s.topk); e.set_buffer(5, s.pfS); e.set_value(6, a);
      e.dispatch_groups(R / 64, nb, 1, 128);
      e.barrier();
      e.set_pipeline("attn_pf_softmax");
      e.set_buffer(0, s.pfS); e.set_buffer(1, sinks); e.set_buffer(2, s.pfP); e.set_value(3, a);
      e.dispatch_groups(nb, 1, 1, 1024);
      e.barrier();
      e.set_pipeline("attn_pf_pv");
      e.set_buffer(0, s.pfP); e.set_buffer(1, s.win[L]); e.set_buffer(2, s.chunk_kv); e.set_buffer(3, ckv);
      e.set_buffer(4, s.topk); e.set_buffer(5, tab_of(s, L)); e.set_buffer(6, out); e.set_value(7, a);
      e.dispatch_groups(kD / 64, nb, 1, 128);
      e.barrier();
    }
  } else {
    SparseArgs a{start, n, start, ntop, 1, R, 1.0f / std::sqrt((float)kD)};
    const int hg = s.opt.pf_heads_tg == 16 ? 16 : 8;
    e.set_pipeline(hg == 16 ? "attn_sparse_h16" : "attn_sparse_h8");
    e.set_buffer(0, q); e.set_buffer(1, s.win[L]); e.set_buffer(2, s.chunk_kv); e.set_buffer(3, ckv);
    e.set_buffer(4, s.topk); e.set_buffer(5, sinks); e.set_buffer(6, tab_of(s, L)); e.set_buffer(7, out);
    e.set_buffer(8, s.part); e.set_buffer(9, s.ml); e.set_value(10, a);
    e.dispatch_groups(kH / hg, 1, n, hg == 16 ? 256 : 128);
  }
  e.barrier();
}

void encode_sparse_verify(Enc& e, State& s, int L, const Buffer& q, const Buffer& chunk_kv, const Buffer& sinks,
                          const Buffer& out, int start, int n, bool fused_combine) {
  const int r = ratio_of(L);
  const int ntop = r ? kTopk : 0;
  const int R = kWin + ntop;
  const Buffer& ckv = r ? s.ckv[src_slot(kv_source_of(L))] : s.win[L];
  static void* p_sp_h8 = Device::get().pipeline("attn_sparse_h8");
  static void* p_sp_h8_p = Device::get().pipeline("attn_sparse_h8_packed");
  static void* p_sp_h16 = Device::get().pipeline("attn_sparse_h16");
  static void* p_sp_lc8 = Device::get().pipeline("attn_sparse_lc_h8");
  static void* p_sp_lc8_p = Device::get().pipeline("attn_sparse_lc_h8_packed");
  static void* p_sp_lc16 = Device::get().pipeline("attn_sparse_lc_h16");
  static void* p_sp_lc8_n = Device::get().pipeline("attn_sparse_lc_h8_n");
  static void* p_sp_lc8_n_p = Device::get().pipeline("attn_sparse_lc_h8_n_packed");
  static void* p_sp_lc16_n = Device::get().pipeline("attn_sparse_lc_h16_n");
  static void* p_comb = Device::get().pipeline("attn_sparse_combine");
  const int rps = std::max(16, s.opt.dec_rows_split / 16 * 16);
  const int splits = (R + rps - 1) / rps;
  const int hg = s.opt.dec_heads_tg == 16 ? 16 : 8;
  const bool lc = fused_combine && splits > 1;
  const bool packed = hg == 8 && s.opt.dec_sparse_packed;
  const float scale = 1.0f / std::sqrt((float)kD);
  const int max_splits = (kWin + kTopk + 15) / 16;
  const size_t part_stride = (size_t)max_splits * kH * kD * 4;
  const size_t ml_stride = (size_t)max_splits * kH * 8;
  static const bool batch_sp = env_int("MACSEEK_VERIFY_BATCH_SP", 1) != 0;
  if (lc && batch_sp && n >= 2 && n <= 8) {
    // Single 3D dispatch (head_groups, n, splits): schedules all n tokens on the same KV split together for L2 reuse!
    SparseArgs a{start, n, start, ntop, splits, rps, scale};
    e.set_pipeline(hg == 16 ? p_sp_lc16_n : (packed ? p_sp_lc8_n_p : p_sp_lc8_n));
    e.set_buffer(0, q); e.set_buffer(1, s.win[L]); e.set_buffer(2, chunk_kv); e.set_buffer(3, ckv);
    e.set_buffer(4, s.topk); e.set_buffer(5, sinks); e.set_buffer(6, tab_of(s, L)); e.set_buffer(7, out);
    e.set_buffer(8, s.part); e.set_buffer(9, s.ml); e.set_value(10, a);
    e.set_buffer(11, s.dec_cnt);
    e.dispatch_groups(kH / hg, n, splits, hg == 16 ? 256 : 128);
    e.barrier();
    return;
  }
  // Fallback / single-token / split-combine path
  for (int t = 0; t < n; t++) {
    const int pos = start + t;
    const Buffer q_t = q.sub((size_t)t * kH * kD * 4, (size_t)kH * kD * 4);
    const Buffer out_t = out.sub((size_t)t * kH * kD * 4, (size_t)kH * kD * 4);
    const Buffer topk_t = s.topk.sub((size_t)t * kTopk * 4, (size_t)kTopk * 4);
    const Buffer part_t = s.part.sub((size_t)t * part_stride, part_stride);
    const Buffer ml_t = s.ml.sub((size_t)t * ml_stride, ml_stride);
    const Buffer cnt_t = s.dec_cnt.sub((size_t)t * 64, 64);
    SparseArgs a{pos, 1, start, ntop, splits, rps, scale};
    e.set_pipeline(lc ? (hg == 16 ? p_sp_lc16 : (packed ? p_sp_lc8_p : p_sp_lc8))
                      : (hg == 16 ? p_sp_h16 : (packed ? p_sp_h8_p : p_sp_h8)));
    e.set_buffer(0, q_t); e.set_buffer(1, s.win[L]); e.set_buffer(2, chunk_kv); e.set_buffer(3, ckv);
    e.set_buffer(4, topk_t); e.set_buffer(5, sinks); e.set_buffer(6, tab_of(s, L)); e.set_buffer(7, out_t);
    e.set_buffer(8, part_t); e.set_buffer(9, ml_t); e.set_value(10, a);
    if (lc) e.set_buffer(11, cnt_t);
    e.dispatch_groups(kH / hg, splits, 1, hg == 16 ? 256 : 128);
  }
  e.barrier();
  if (!lc) {
    for (int t = 0; t < n; t++) {
      const int pos = start + t;
      const Buffer out_t = out.sub((size_t)t * kH * kD * 4, (size_t)kH * kD * 4);
      const Buffer part_t = s.part.sub((size_t)t * part_stride, part_stride);
      const Buffer ml_t = s.ml.sub((size_t)t * ml_stride, ml_stride);
      CombArgs c{pos, splits};
      e.set_pipeline(p_comb);
      e.set_buffer(0, part_t); e.set_buffer(1, ml_t); e.set_buffer(2, sinks); e.set_buffer(3, tab_of(s, L));
      e.set_buffer(4, out_t); e.set_value(5, c);
      e.dispatch_groups(kH, 1, 1, 128);
    }
    e.barrier();
  }
}

void encode_window_commit(Enc& e, State& s, int L, int start, int n) {
  const int first = std::max(0, n - kWin);
  CommitArgs a{start, first};
  e.set_pipeline("attn_window_commit");
  e.set_buffer(0, s.chunk_kv); e.set_buffer(1, s.win[L]); e.set_value(2, a);
  e.dispatch_groups(n - first, 1, 1, 64);
  e.barrier();
}

void encode_quant_sim(Enc& e, const Buffer& x, uint32_t n, int mode) {
  QuantArgs a{n, mode};
  e.set_pipeline("attn_quant_sim");
  e.set_buffer(0, x); e.set_value(1, a);
  uint32_t threads = (n / 4 + 255) / 256 * 256;
  e.dispatch_groups(threads / 256, 1, 1, 256);
}

void encode_layer(Enc& e, State& s, const LayerIO& io, int start, int n) {
  const int L = io.layer;
  if (L < 0 || L >= kLayers || n < 1 || n > s.opt.max_chunk || start < 0 || start + n > s.opt.max_pos) {
    fprintf(stderr, "attn::encode_layer: bad call layer=%d start=%d n=%d (max_chunk %d, max_pos %d)\n", L, start, n,
            s.opt.max_chunk, s.opt.max_pos);
    abort();
  }
  encode_kv_window(e, s, L, io.kv, io.kv_norm, start, n);
  if (is_kv_source(L)) { bool ws; compress_groups(e, s, L, io, start, n, ws); }
  e.barrier();
  if (is_index_source(L)) {
    if (n == 1) encode_index_decode(e, s, L, io.idx_q, io.idx_w, start);
    else encode_index_prefill(e, s, L, io.idx_q, io.idx_w, start, n);
  }
  encode_sparse(e, s, L, io.q, io.sinks, io.out, start, n, false, {}, io.out_f16);
  if (n > 1) encode_window_commit(e, s, L, start, n);
}

}  // namespace ms::attn
