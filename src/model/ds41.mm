// DeepSeek-V4.1-Flash forward pass. See ds41.hpp, SPEC.md §3, docs/integration.md.
#import <Metal/Metal.h>
#include "model/ds41.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sys/stat.h>
#include <thread>
#include <type_traits>

#include "core/env.hpp"
#include "core/model_path.hpp"
#include "core/startup.hpp"
#include "core/timer.hpp"
#include "gguf/gguf.hpp"
#include "kernels/arch.hpp"
#include "kernels/attn.hpp"
#include "kernels/quant.hpp"
#include "model/dec_layer.hpp"
#include "model/engram_hash.hpp"
#include "model/prefill_fuse.hpp"
#include "store/engram.hpp"
#include "store/experts.hpp"
#include "store/prefetch_policy.hpp"
#include "store/memguard.hpp"
#include "store/weights.hpp"

namespace ms::ds41 {

using q::QType;

ModelOptions ModelOptions::from_env() {
  ModelOptions o;
  o.model_path = env_str("MACSEEK_MODEL", "");
  o.mmproj_path = env_str("MACSEEK_MMPROJ", "");
  o.engram_path = env_str("MACSEEK_ENGRAM", "");
  if (o.engram_path.empty()) o.engram_path = env_str("MACSEEK_ENGRAM_GGUF", "");
  o.arena_gb = env_f("MACSEEK_ARENA_GB", 0);
  o.max_chunk = (int)env_int("MACSEEK_CHUNK", 4096);
  o.actq_out = env_int("MACSEEK_ACTQ_OUT", env_int("MACSEEK_ACTQ", 0)) != 0;
  o.moe_group = (int)env_int("MACSEEK_MOE_GROUP", 64);
  o.verbose = env_bool("MACSEEK_VERBOSE", true);
  return o;
}

// W / LayerW: model/dec_layer.hpp (shared with the decode layer encoder)

struct Model::Impl {
  std::vector<LayerW> L;
  W out_norm, head;
  std::vector<W> pred_w;             // Q8_0 copies of each layer's router (prediction only: never affects outputs)
  attn::State ast;
  arch::Scratch asc;
  int maxn = 0;
  // activations
  Buffer h, x, sub, mixA, mixF, mix_ident, qa, qrn, q, kv, ckv, cgate, iq, iw, aout, aout16, otmp, oa, rlog, rids, rw;
  Buffer pf_ws, dec_edeq, dec_ekv, dec_oa;
  Buffer embrows, erow, edeq, ekv, logits, amax_i, amax_v, topk_v, topk_i, topk_lse, moe_dec_scratch;
  size_t last_logits_offset = 0;
  Buffer vl_mask, vl_pos, vl_emb;
  Buffer moe_scr[2], route_dev[2];
  bool moe_scr_owned[2] = {false, false};
  Buffer plog;                       // decode: router logits of layers l+1..l+D applied to layer l's FFN input
  Buffer plog_n;
  Buffer dbg, dbg2;                        // MACSEEK_DBG_DUMP: per-layer FFN input x (after attention) / layer output x
  Buffer erow_b[2]; int erow_cur = 0;   // engram row buffers: current chunk / next chunk prefetch
  struct EPend { bool active = false; const int32_t* toks = nullptr; int n = 0, pos = 0, b = 0; EngramHasher::State next_state; EngramFetcher::Ticket t0, t1; } epend;
  Buffer tbl;                        // decode table mode: [40][6][3] device addresses of the routed experts
  bool weights_resident = false;
  bool cache_flushed = false;
  MemStatus mem_base;
  std::atomic<bool> mem_pressure{false};
  uint64_t dec_steps = 0;
  // Next-token decode command buffer pre-encoded during the previous token's encode_head GPU tail.
  struct PreEnc {
    std::unique_ptr<Enc> enc;
    int pos = -1;
    uint64_t b0 = 0, ev_eng = 0, ev_eng1 = 0;
    int hcur = 0;
    bool engram_overlap = false;
    bool engram_split = false;
    void clear() { if (enc) { enc->discard(); enc.reset(); } pos = -1; }
  } pre;
  static constexpr int kPredTrackMax = 10;
  struct PredAdapt {
    float rank_acc[40][kPredTrackMax];
    int last_ids[40][kPredTrackMax];
    int last_cnt[40] = {};
    float last_plog[40][384];
    float bias_ema[40][384];
    int bias_n[40] = {};
    bool has_plog[40] = {};
    void reset() {
      for (int l = 0; l < 40; l++) {
        last_cnt[l] = 0;
        bias_n[l] = 0;
        has_plog[l] = false;
        for (int r = 0; r < kPredTrackMax; r++) rank_acc[l][r] = std::max(0.15f, 0.85f - 0.08f * r);
        for (int e = 0; e < 384; e++) { last_plog[l][e] = 0.f; bias_ema[l][e] = 0.f; }
      }
    }
    void update_bias(int l, const float* true_logits, float alpha) {
      if (!has_plog[l] || alpha <= 0.f) return;
      float* ema = bias_ema[l];
      const float* pl = last_plog[l];
      bias_n[l]++;
      const float a = std::max(alpha, 1.0f / (float)bias_n[l]);
      const float keep = 1.0f - a;
      for (int e = 0; e < 384; e++) ema[e] = keep * ema[e] + a * (true_logits[e] - pl[e]);
      has_plog[l] = false;
    }
    void update(int l, const int* actual6) {
      const int cnt = last_cnt[l];
      if (cnt <= 0) return;
      for (int r = 0; r < cnt; r++) {
        int id = last_ids[l][r];
        bool hit = (id == actual6[0] || id == actual6[1] || id == actual6[2] ||
                    id == actual6[3] || id == actual6[4] || id == actual6[5]);
        rank_acc[l][r] = 0.94f * rank_acc[l][r] + 0.06f * (hit ? 1.0f : 0.0f);
      }
      last_cnt[l] = 0;
    }
  } pred_adapt;
  struct L0Entry { int32_t tok = -1; int16_t ids[6] = {}; };
  std::vector<L0Entry> l0_tab;
  // Lazy scratch buffers for bit-exact speculative verify_step (n <= 8, ~8.5 MB total).
  struct VerifyBufs {
    bool init = false;
    Buffer h, h2, x, sub, mixA, mixF;
    Buffer qa, qrn, q, kv, ckv[4], cgate[4], iq, iw, aout, oa;
    Buffer rids, rw, plog, plog2, ekv[2], edeq;
    Buffer kv_stage;     // half [40][8][512]
    Buffer moe_scratch;  // float [8 * 7 * 2304]
    Buffer ptr_tbl;      // [40] x 4096 B (each: n*6 QDecPtr = 1152 B max)
    Buffer uniq_tbl;     // [40] x 8192 B ([0..47] u1, [48..71] uM, [72..95] u2, [96..111] u3+, [112..135] u5+)
    Buffer ind_tbl;      // [40] x 64 B (five MTLDispatchThreadgroupsIndirectArguments: u1, uM, u2, u3+, u5+)
    Buffer logits;       // float [8][vocab]
    Buffer arg, arg_val; // uint32 [8], float [8]
    std::vector<char> cst_bak[4];
    void ensure_init(const Config& cfg, const attn::State& ast) {
      if (init) return;
      auto& d = Device::get();
      auto AV = [&](size_t bytes, const char* lbl) { return d.alloc(bytes, lbl, true); };
      constexpr int M = 8;
      h = AV(M * 20480ull * 4, "v.h");
      h2 = AV(M * 20480ull * 4, "v.h2");
      x = AV(M * 5120ull * 4, "v.x");
      sub = AV(M * 5120ull * 4, "v.sub");
      mixA = AV(M * 24ull * 4, "v.mixA");
      mixF = AV(M * 24ull * 4, "v.mixF");
      qa = AV(M * 1280ull * 4, "v.qa");
      qrn = AV(M * 1280ull * 4, "v.qrn");
      q = AV(M * 32768ull * 4, "v.q");
      kv = AV(M * 512ull * 4, "v.kv");
      for (int i = 0; i < 4; i++) {
        ckv[i] = AV(M * 512ull * 4, "v.ckv");
        cgate[i] = AV(M * 512ull * 4, "v.cgate");
        cst_bak[i].resize(ast.cst[i].size);
      }
      iq = AV(M * 4096ull * 4, "v.iq");
      iw = AV(M * 32ull * 4, "v.iw");
      aout = AV(M * 32768ull * 4, "v.aout");
      oa = AV(M * 8192ull * 4, "v.oa");
      rids = AV(M * 6ull * 4, "v.rids");
      rw = AV(M * 6ull * 4, "v.rw");
      plog = AV(M * 384ull * 4, "v.plog");
      plog2 = AV(M * 384ull * 4, "v.plog2");
      ekv[0] = AV(M * 25600ull * 4, "v.ekv0");
      ekv[1] = AV(M * 25600ull * 4, "v.ekv1");
      edeq = AV(M * 24ull * 256 * 4, "v.edeq");
      kv_stage = AV((size_t)cfg.n_layers * M * 512ull * 2, "v.kv_stage");
      moe_scratch = AV(q::moe_verify_scratch_bytes(M), "v.moe_scr");
      ptr_tbl = AV((size_t)cfg.n_layers * 4096ull, "v.ptr_tbl");
      uniq_tbl = AV((size_t)cfg.n_layers * 8192ull, "v.uniq_tbl");
      ind_tbl = AV((size_t)cfg.n_layers * 64ull, "v.ind_tbl");
      logits = AV((size_t)M * cfg.vocab * 4, "v.logits");
      arg = AV(M * 4ull, "v.arg");
      arg_val = AV(M * 4ull, "v.arg_val");
      init = true;
    }
  } vbuf;
};

static W wt(const Weights& w, const std::string& name) {
  const WTensor* t = w.find(name);
  if (!t) return W{};
  if (t->n_dims < 1 || t->n_dims > 4 || t->ne[0] <= 0 || t->ne[0] > std::numeric_limits<int>::max()) {
    fprintf(stderr, "macseek: invalid tensor '%s' dims (n_dims=%d, ne[0]=%lld)\n",
            name.c_str(), t->n_dims, (long long)t->ne[0]);
    abort();
  }
  W r; r.b = t->buf; r.t = (QType)(int)t->type;
  r.cols = (int)t->ne[0];
  // GGUF stores tensors contiguously with ne[0] fastest. Block-diagonal weights (attn_output_a) are 3D
  // [cols][rows_per_group][groups] and are consumed as one flat [groups*rows_per_group][cols] matrix with the
  // group count passed by the caller; the logical row count is therefore the product of the outer dimensions.
  int64_t rows = 1;
  for (int i = 1; i < t->n_dims; i++) {
    const int64_t d = (int64_t)t->ne[i];
    if (d <= 0 || rows > std::numeric_limits<int>::max() / d) {
      fprintf(stderr, "macseek: invalid tensor '%s' outer dim %d (%lld, rows=%lld)\n",
              name.c_str(), i, (long long)d, (long long)rows);
      abort();
    }
    rows *= d;
  }
  r.rows = (int)rows;
  return r;
}
static std::string ln(int l, const char* s) { char b[128]; snprintf(b, sizeof b, "blk.%d.%s", l, s); return b; }

static void fill(Enc& e, const Buffer& y, size_t nfloats, float v = 0.f) {
  uint32_t n4 = (uint32_t)(nfloats / 4);
  e.set_pipeline("m_fill"); e.set_buffer(0, y); e.set_value(1, v); e.set_value(2, n4);
  e.dispatch_threads(n4, 1, 1, 256);
}

void normalize_idx_k_bf16(QType src_type, const void* src_bytes, uint16_t* dst) {
  auto f32_to_bf16 = [](float f) -> uint16_t {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) <= 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
  };
  constexpr size_t n_el = 128ull * 512ull;
  const uint8_t* src = (const uint8_t*)src_bytes;
  if (src_type == QType::BF16) {
    memcpy(dst, src, n_el * 2);
  } else if (src_type == QType::Q8_0) {
    for (int r = 0; r < 128; r++) {
      for (int b = 0; b < 512 / 32; b++) {
        const uint8_t* blk = src + ((size_t)r * (512 / 32) + (size_t)b) * 34;
        _Float16 dh; memcpy(&dh, blk, 2);
        const float sc = (float)dh;
        const int8_t* qs = (const int8_t*)(blk + 2);
        for (int i = 0; i < 32; i++) dst[(size_t)r * 512 + (size_t)b * 32 + (size_t)i] = f32_to_bf16(sc * (float)qs[i]);
      }
    }
  } else if (src_type == QType::F32) {
    const float* fs = (const float*)src;
    for (size_t i = 0; i < n_el; i++) dst[i] = f32_to_bf16(fs[i]);
  } else if (src_type == QType::F16) {
    const _Float16* hs = (const _Float16*)src;
    for (size_t i = 0; i < n_el; i++) dst[i] = f32_to_bf16((float)hs[i]);
  } else {
    fprintf(stderr, "macseek: unsupported indexer.attn_k type %s (%d)\n", q::type_name(src_type), (int)src_type);
    abort();
  }
}

// y[n][rows] = x[n][cols] . W^T  (picks decode / small-n / prefill kernel)
static int mvn_max() { static const int v = (int)env_int("MACSEEK_MATVEC_N_MAX", 16); return v; }   // small-n path
static void linear(Enc& e, const W& w, const Buffer& x, const Buffer& y, int n, bool acc = false) {
  if (n == 1) q::encode_matvec(e, w.t, w.b, w.rows, w.cols, x, y, acc);
  else if (n <= mvn_max()) q::encode_matvec_n(e, w.t, w.b, w.rows, w.cols, x, y, n, acc);
  else q::encode_matmul(e, w.t, w.b, w.rows, w.cols, x, y, n, acc);
}

Model::~Model() {
  if (p_) p_->pre.clear();
  if (p_ && p_->weights_resident && w_) Device::get().remove_resident(w_->buffers());
}

const MemStatus& Model::mem_base() const { return p_->mem_base; }

bool Model::mem_pressure() const { return p_->mem_pressure.load(std::memory_order_relaxed); }

Model::Model(const ModelOptions& o) : p_(std::make_unique<Impl>()), o_(o) {
  Timer t;
  g_ = std::make_unique<Gguf>(o.model_path.empty() ? Gguf::default_model_path() : o.model_path);
  std::string ext_engram_path;
  if (!g_->find("per_layer_token_embd.weight")) {
    ext_engram_path = o.engram_path.empty() ? find_engram_path(g_->path(0)) : o.engram_path;
    if (ext_engram_path.empty() || !Gguf::exists(ext_engram_path)) {
      fprintf(stderr, "macseek: per_layer_token_embd.weight not in model GGUF and no external Engram GGUF found "
                      "(place *Engram*.gguf next to the model or pass --engram / MACSEEK_ENGRAM)\n");
      abort();
    }
    engram_g_ = std::make_unique<Gguf>(ext_engram_path);
    engram_filename_ = engram_g_->basename(0);
  }
  {
    std::string verr;
    if (!validate_gguf_types(*g_, cfg_.n_layers, &verr, engram_g_.get())) {
      fprintf(stderr, "macseek: %s\n", verr.c_str());
      abort();
    }
  }
  quant_profile_ = extract_quant_profile(*g_, cfg_.n_layers, engram_g_.get());
  auto& d = Device::get();
  w_ = std::make_unique<Weights>(*g_);
  p_->weights_resident = d.add_resident(w_->buffers());
  te_ = std::make_unique<TokenEmbd>(*g_, w_.get());
  if (o.verbose) fprintf(stderr, "macseek: weights %.2f GiB in %.0f ms (%.1f GB/s)\n", w_->bytes() / 1073741824.0, w_->load_ms(), w_->gbps());

  auto& P = *p_;
  P.L.resize(cfg_.n_layers);
  for (int l = 0; l < cfg_.n_layers; l++) {
    LayerW& L = P.L[l];
    auto g = [&](const char* s) { return wt(*w_, ln(l, s)); };
    L.attn_norm = g("attn_norm.weight"); L.ffn_norm = g("ffn_norm.weight");
    L.q_a = g("attn_q_a.weight"); L.q_a_norm = g("attn_q_a_norm.weight"); L.q_b = g("attn_q_b.weight");
    L.kv = g("attn_kv.weight"); L.kv_norm = g("attn_kv_a_norm.weight");
    L.o_a = g("attn_output_a.weight"); L.o_b = g("attn_output_b.weight"); L.sinks = g("attn_sinks.weight");
    L.c_kv = g("attn_compressor_kv.weight"); L.c_gate = g("attn_compressor_gate.weight"); L.c_norm = g("attn_compressor_norm.weight");
    L.idx_qb = g("indexer.attn_q_b.weight"); L.idx_proj = g("indexer.proj.weight");
    L.idx_k = g("indexer.attn_k.weight"); L.idx_knorm = g("indexer.k_norm.weight");
    L.gate_inp = g("ffn_gate_inp.weight"); L.bias = g("exp_probs_b.bias"); L.bias_vl = g("exp_probs_b_vl.bias");
    L.sh_gate = g("ffn_gate_shexp.weight"); L.sh_up = g("ffn_up_shexp.weight"); L.sh_down = g("ffn_down_shexp.weight");
    L.hc_attn_fn = g("hc_attn_fn.weight"); L.hc_attn_scale = g("hc_attn_scale.weight"); L.hc_attn_base = g("hc_attn_base.weight");
    L.hc_ffn_fn = g("hc_ffn_fn.weight"); L.hc_ffn_scale = g("hc_ffn_scale.weight"); L.hc_ffn_base = g("hc_ffn_base.weight");
    L.engram_kv = g("engram_kv.weight"); L.engram_gate = g("engram_gate.weight");
  }
  P.out_norm = wt(*w_, "output_norm.weight");
  P.head = wt(*w_, "output.weight");
  {  // attn_kv.metal reads indexer.attn_k as raw BF16 [128][512]; dequantize Q8_0 / F16 / F32 GGUF tensors once at load
    int need = 0;
    for (int l = 0; l < cfg_.n_layers; l++) {
      const W& ik = P.L[l].idx_k;
      if (!ik) continue;
      if (ik.rows != 128 || ik.cols != 512) {
        fprintf(stderr, "macseek: unexpected indexer.attn_k shape [%d, %d]\n", ik.rows, ik.cols);
        abort();
      }
      if (ik.t != QType::BF16) need++;
    }
    if (need > 0) {
      const size_t n_el = 128ull * 512ull;
      Buffer all = d.alloc(n_el * 2 * (size_t)need, "idx_k_bf16");
      int slot = 0;
      for (int l = 0; l < cfg_.n_layers; l++) {
        W& ik = P.L[l].idx_k;
        if (!ik || ik.t == QType::BF16) continue;
        uint16_t* dst = (uint16_t*)all.cpu() + (size_t)slot * n_el;
        normalize_idx_k_bf16(ik.t, ik.b.cpu(), dst);
        ik.b = all.sub((size_t)slot * n_el * 2, n_el * 2);
        ik.t = QType::BF16;
        slot++;
      }
      if (p_->weights_resident) d.add_resident({all});
    }
  }
  const bool parallel_router_init = env_int("MACSEEK_PARALLEL_ROUTER_INIT", 1) != 0;
  const bool fused_router_init = env_int("MACSEEK_FUSED_ROUTER_INIT", 1) != 0;
  const bool pred_q4 = env_int("MACSEEK_PRED_Q4", 1) != 0;
  bool pred_done = false;
  {  // Router weights: use native BF16 buffers directly (zero extra RAM on BF16 packs like ISTA-DASLab GSQ-RCO);
     // for F32 packs whose low 16 bits are all zero, pack a bit-exact BF16 copy (halves 315 MB/tok DRAM reads).
     // Only widen BF16 router weights to F32 if the user explicitly disables BF16 routing (MACSEEK_ROUTER_BF16=0).
    const int R = 384, C = 5120, nb = C / 32;
    const size_t n_el = (size_t)R * (size_t)C;
    const bool router_bf16_en = env_bool("MACSEEK_ROUTER_BF16", true);
    int n_bf16 = 0;
    std::vector<int> f32_layers;
    std::vector<const uint32_t*> f32_srcs;
    for (int l = 0; l < cfg_.n_layers; l++) {
      const W& gi = P.L[l].gate_inp;
      if (gi.t == QType::BF16) {
        if (gi.rows != R || gi.cols != C) {
          fprintf(stderr, "macseek: unexpected ffn_gate_inp shape [%d, %d]\n", gi.rows, gi.cols);
          abort();
        }
        n_bf16++;
      } else if (gi.t == QType::F32 && gi.rows == R && gi.cols == C) {
        f32_layers.push_back(l);
        f32_srcs.push_back((const uint32_t*)gi.b.cpu());
      }
    }
    if (!router_bf16_en && n_bf16 > 0) {
      Buffer all = d.alloc(n_el * 4 * (size_t)n_bf16, "gate_inp_f32", false);
      int slot = 0;
      for (int l = 0; l < cfg_.n_layers; l++) {
        W& gi = P.L[l].gate_inp;
        if (gi.t != QType::BF16) continue;
        bf16_to_f32_layer((const uint16_t*)gi.b.cpu(), (uint32_t*)all.cpu() + (size_t)slot * n_el, n_el);
        gi.b = all.sub((size_t)slot * n_el * 4, n_el * 4);
        gi.t = QType::F32;
        slot++;
      }
      if (p_->weights_resident) d.add_resident({all});
    } else if (router_bf16_en) {
      for (int l = 0; l < cfg_.n_layers; l++) {
        if (P.L[l].gate_inp.t == QType::BF16) P.L[l].gate_inp_bf16 = P.L[l].gate_inp.b;
      }
      if (fused_router_init && f32_layers.size() == (size_t)cfg_.n_layers) {
        const size_t bb = pred_q4 ? 18 : 34;
        const size_t rb = (size_t)nb * bb;
        Buffer bf16_all = d.alloc(n_el * 2 * f32_layers.size(), "gate_inp_bf16", false);
        Buffer pred_all = d.alloc(rb * R * cfg_.n_layers, "pred_w", false);
        std::vector<const float*> f32_float_srcs(f32_layers.size());
        for (size_t i = 0; i < f32_layers.size(); i++) {
          f32_float_srcs[i] = (const float*)P.L[f32_layers[i]].gate_inp.b.cpu();
        }
        const bool all_exact = router_prepare_weights(f32_float_srcs.data(), (uint16_t*)bf16_all.cpu(),
                                                      (uint8_t*)pred_all.cpu(), cfg_.n_layers, R, C, pred_q4,
                                                      parallel_router_init);
        if (all_exact) {
          for (size_t i = 0; i < f32_layers.size(); i++) {
            P.L[f32_layers[i]].gate_inp_bf16 = bf16_all.sub(i * n_el * 2, n_el * 2);
          }
        } else {
          d.release(bf16_all);
        }
        P.pred_w.resize(cfg_.n_layers);
        for (int l = 0; l < cfg_.n_layers; l++) {
          W w; w.b = pred_all.sub((size_t)l * rb * R, rb * R); w.t = pred_q4 ? QType::Q4_0 : QType::Q8_0; w.rows = R; w.cols = C;
          P.pred_w[l] = w;
        }
        pred_done = true;
      } else if (!f32_layers.empty() &&
                 router_layers_all_bf16_exact(f32_srcs.data(), (int)f32_srcs.size(), n_el, parallel_router_init)) {
        Buffer all = d.alloc(n_el * 2 * f32_layers.size(), "gate_inp_bf16", false);
        router_f32_to_bf16(f32_srcs.data(), (uint16_t*)all.cpu(), (int)f32_srcs.size(), n_el, parallel_router_init);
        for (size_t i = 0; i < f32_layers.size(); i++) {
          P.L[f32_layers[i]].gate_inp_bf16 = all.sub(i * n_el * 2, n_el * 2);
        }
      }
    }
  }
  if (!pred_done) {  // Q4_0 (default) or Q8_0 router copies for next-layer prediction (100% output-invariant; Q4_0 halves DRAM + frees 39.3 MB RAM)
    const int R = 384, C = 5120, nb = C / 32;
    const size_t bb = pred_q4 ? 18 : 34;
    const size_t rb = (size_t)nb * bb;
    Buffer all = d.alloc(rb * R * cfg_.n_layers, "pred_w", false);
    P.pred_w.resize(cfg_.n_layers);
    std::vector<const void*> layer_srcs((size_t)cfg_.n_layers, nullptr);
    std::vector<uint8_t> layer_bf16((size_t)cfg_.n_layers, 0);
    for (int l = 0; l < cfg_.n_layers; l++) {
      const W& gi = P.L[l].gate_inp;
      if (gi.rows != R || gi.cols != C || (gi.t != QType::F32 && gi.t != QType::BF16)) {
        fprintf(stderr, "macseek: unexpected ffn_gate_inp shape [%d, %d] or type %s on layer %d\n",
                gi.rows, gi.cols, q::type_name(gi.t), l);
        abort();
      }
      layer_srcs[l] = gi.b.cpu();
      layer_bf16[l] = gi.t == QType::BF16 ? 1 : 0;
    }
    router_quantize_pred_mixed(layer_srcs.data(), layer_bf16.data(), (uint8_t*)all.cpu(), cfg_.n_layers, R, C, pred_q4,
                               parallel_router_init);
    for (int l = 0; l < cfg_.n_layers; l++) {
      W w; w.b = all.sub((size_t)l * rb * R, rb * R); w.t = pred_q4 ? QType::Q4_0 : QType::Q8_0; w.rows = R; w.cols = C;
      P.pred_w[l] = w;
    }
  }

  // engram hashing
  const TensorInfo& pe = (engram_g_ ? *engram_g_ : *g_).at("per_layer_token_embd.weight");
  if (pe.n_dims != 2 || pe.ne[0] != 256 || pe.ne[1] <= 0) {
    fprintf(stderr, "macseek: invalid per_layer_token_embd.weight shape (%dD [%lld, %lld])\n",
            pe.n_dims, (long long)pe.ne[0], (long long)pe.ne[1]);
    abort();
  }
  ehp_ = std::make_unique<EngramHashParams>();
  if (!ehp_->init(g_->get_arr_i64("deepseek41.engram.token_map"), g_->get_i64("deepseek41.engram.pad_token_id", 2),
                  g_->get_arr_i64("deepseek41.ple.layer_multipliers"), g_->get_arr_i64("deepseek41.ple.head_vocab_sizes"),
                  g_->get_arr_i64("deepseek41.ple.head_offsets"), (uint64_t)pe.ne[1], (uint64_t)cfg_.vocab)) {
    fprintf(stderr, "macseek: engram metadata invalid\n"); abort();
  }
  hasher_ = std::make_unique<EngramHasher>(ehp_.get());
  if (engram_g_) {
    ef_ = std::make_unique<EngramFetcher>(*engram_g_);
    if (o.verbose) fprintf(stderr, "macseek: external engram %s (%s)\n", ext_engram_path.c_str(), type_name(ef_->type()));
  } else {
    ef_ = std::make_unique<EngramFetcher>(*g_);
  }

  // attention state
  attn::Options ao = attn::Options::from_env();
  ao.max_chunk = o.max_chunk;
  o_.max_chunk = ao.max_chunk;
  attn::init(P.ast, ao);
  (void)q::moe_prefill_layout_ok();
  P.maxn = o_.max_chunk;
  P.asc = arch::Scratch::create(std::max(P.maxn, 64), 16);

  const size_t n = P.maxn;
  auto A = [&](size_t bytes, const char* lbl) { return d.alloc(bytes, lbl, true); };
  auto AS = [&](size_t bytes, const char* lbl) { return d.alloc(bytes, lbl, false); };
  P.h = AS(n * 4 * 5120 * 4, "h"); P.x = AS(n * 5120 * 4, "x"); P.sub = AS(n * 5120 * 4, "sub");
  P.mixA = AS(n * 24 * 4, "mixA"); P.mixF = A(n * 24 * 4, "mixF");
  P.mix_ident = A(24 * 4, "mix_ident"); arch::fill_identity_mix((float*)P.mix_ident.cpu());
  P.pred_adapt.reset();
  P.l0_tab.assign((size_t)cfg_.vocab, {});
  P.qa = AS(n * 1280 * 4, "qa"); P.qrn = AS(n * 1280 * 4, "qrn");
  P.kv = AS(n * 512 * 4, "kv"); P.ckv = AS(n * 512 * 4, "ckv"); P.cgate = AS(n * 512 * 4, "cgate");
  P.iq = AS(n * 4096 * 4, "iq"); P.iw = AS(n * 32 * 4, "iw");
  // MACSEEK_SCRATCH_ALIAS=1: unified 1 GiB prefill workspace (pf_ws = 2 x [n][32768] f32) shared across disjoint
  // phases: engram (edeq+ekv inside q), attention (q+aout), wo_a/wo_b (aout16+otmp+oa inside q), and MoE prefill
  // (moe_scr[0..1] across q+aout). Frees ~1.51 GiB for the expert arena; bit-identical.
  static const bool alias = env_int("MACSEEK_SCRATCH_ALIAS", 1) != 0;
  static const bool lazy_on_init = env_int("MACSEEK_LAZY_EKV", 1) != 0;
  const size_t q_bytes = n * 32768 * 4;
  P.dec_edeq = A(2 * 6144 * 4, "dec_edeq");
  P.dec_ekv = A(2 * 25600 * 4, "dec_ekv");
  P.dec_oa = A(8192 * 4, "dec_oa");
  if (alias) {
    P.pf_ws = AS(2 * q_bytes, "pf_ws");
    P.q = P.pf_ws.sub(0, q_bytes);
    P.aout = P.pf_ws.sub(q_bytes, q_bytes);
    P.aout16 = P.q.sub(0, n * 32768 * 2);
    P.otmp = P.q.sub(n * 32768 * 2, n * 8192 * 4);
    P.oa = P.q.sub(n * 32768 * 2 + n * 8192 * 4, n * 8192 * 4);
    if (lazy_on_init) {
      P.edeq = P.q.sub(0, n * 6144 * 4);
      P.ekv = P.q.sub(n * 6144 * 4, n * 25600 * 4);
    } else {
      P.edeq = AS(n * 6144 * 4, "edeq");
      P.ekv = AS(2 * n * 25600 * 4, "ekv");
    }
  } else {
    P.q = AS(q_bytes, "q");
    P.aout = AS(q_bytes, "aout");
    P.aout16 = AS(n * 32768 * 2, "aout16"); P.otmp = AS(n * 8192 * 4, "otmp");
    P.oa = AS(n * 8192 * 4, "oa");
    P.edeq = AS(n * 6144 * 4, "edeq"); P.ekv = AS(2 * n * 25600 * 4, "ekv");
  }
  const size_t emb_rb = (size_t)te_->row_bytes();
  const size_t eng_rb = (size_t)ef_->row_bytes();
  P.rlog = AS(n * 384 * 4, "rlog"); P.rids = A(n * 6 * 4, "rids"); P.rw = A(n * 6 * 4, "rw");
  P.embrows = AS(n * emb_rb + 16384, "embrows"); P.erow = AS(2 * n * 24 * eng_rb + 16384, "erow");
  P.erow_b[0] = P.erow; P.erow_b[1] = AS(2 * n * 24 * eng_rb + 16384, "erow2");
  P.dbg = AS(80 * 5120 * 4 + 16384, "dbg"); P.dbg2 = AS(3 * 8 * 32768 * 4 + 16384, "dbg2");
  // Allocate 1 logits row (517 KiB) at startup; grow on demand only if logits_all (macseek logits) is requested.
  // Saves 504 MiB for the expert arena in serve / gen / bench / snapshot.
  P.logits = A((size_t)cfg_.vocab * 4, "logits");
  P.amax_i = A(64, "amax_i"); P.amax_v = A(64, "amax_v");
  P.topk_v = A(64 * 4, "topk_v"); P.topk_i = A(64 * 4, "topk_i"); P.topk_lse = A(64, "topk_lse");
  P.plog = A(4 * 384 * 4, "plog"); P.plog_n = AS(n * 384 * 4, "plog_n"); P.tbl = A(40 * 4096, "tbl");
  P.moe_dec_scratch = A(q::moe_decode_scratch_bytes(), "moe_dec");
  const int total = (int)n * 6;
  for (int i = 0; i < 2; i++) {
    if (alias && q_bytes >= q::moe_prefill_scratch_bytes(std::min(total, 8192), (int)n, o.moe_group)) {
      P.moe_scr[i] = P.pf_ws.sub((size_t)i * q_bytes, q_bytes);
      P.moe_scr_owned[i] = false;
    } else {
      P.moe_scr[i] = AS(q::moe_prefill_scratch_bytes(std::min(total, 8192), (int)n, o.moe_group), "moe_pf");
      P.moe_scr_owned[i] = true;
    }
    P.route_dev[i] = AS((size_t)total * 4 * 3 + 4096, "route");
  }

  // optional vision tower (mmproj*.gguf): load BEFORE sizing the expert arena so memguard accounts for its ~1.1 GiB
  {
    const std::string mpath = g_->path(0);
    std::string use_vp = o.mmproj_path.empty() ? find_mmproj_path(mpath) : o.mmproj_path;
    if (use_vp == "none" || use_vp == "0" || use_vp == "off" || use_vp == "false") use_vp.clear();
    if (!use_vp.empty()) {
      std::string verr;
      auto cand = VisionEncoder::load(use_vp, &verr, o.verbose);
      if (!attach_vision_projector(vision_, std::move(cand), cfg_.dim, &verr) && o.verbose)
        fprintf(stderr, "macseek: warning: vision load failed (%s)\n", verr.c_str());
    }
  }
  P.vl_mask = A(n, "vl_mask");
  P.vl_pos = A(n * 4, "vl_pos");

  // expert cache last: size dynamically from host MemStatus, Metal recommendedMaxWorkingSetSize, and model working set
  ExpertLayout layout = ExpertLayout::from_gguf(*g_);
  if (layout.n_layers != cfg_.n_layers || layout.n_experts != cfg_.n_experts) {
    fprintf(stderr, "macseek: expert layout mismatch (%d layers x %d experts, expected %d x %d)\n",
            layout.n_layers, layout.n_experts, cfg_.n_layers, cfg_.n_experts);
    abort();
  }
  ExpertCacheOptions co = ExpertCacheOptions::from_env();
  const uint64_t rec_ws = (uint64_t)d.recommended_working_set();
  const uint64_t model_ws = layout.coalesced_working_set_bytes(co.class_slack_pct);

  // memory freed by a process that just exited takes a moment to show up: settle only if host RAM is the bottleneck
  MemStatus ms0 = mem_status();
  ArenaBudgetRequest breq = arena_budget_request_from_env(ms0, rec_ws, model_ws, o.arena_gb);
  ArenaBudgetResult budget = compute_arena_budget(breq);
  if (budget.host_clamped) {
    SettleConfig sc;
    sc.planned = breq.planned_other;
    sc.headroom = breq.headroom;
    uint64_t settle_cap =
        breq.auto_arena ? breq.explicit_cap : (breq.explicit_cap > 0 ? breq.explicit_cap : kLegacyArenaCapBytes);
    if (breq.auto_arena && model_ws > 0) {
      settle_cap = settle_cap > 0 ? std::min(settle_cap, model_ws) : model_ws;
    }
    if (settle_cap == 0) {
      settle_cap = budget.has_gpu_budget ? budget.gpu_allowed : kLegacyArenaCapBytes;
    }
    sc.cap = settle_cap;
    sc.gpu_budget = budget.has_gpu_budget ? budget.gpu_budget : 0;
    sc.adaptive = env_int("MACSEEK_SETTLE_ADAPTIVE", 1) != 0;
    ms0 = settle_memory(ms0, sc, [] { return mem_status(); },
                        [](int us) { std::this_thread::sleep_for(std::chrono::microseconds(us)); });
    breq.mem = ms0;
    budget = compute_arena_budget(breq);
  }
  const uint64_t arena = budget.arena_bytes;
  if (o.verbose || arena == 0) {
    fprintf(stderr,
            "macseek: budget (%s): metal_ws %.2f GiB | gpu_budget %.2f GiB | model_ws %.2f GiB | arena %.2f GiB\n",
            breq.auto_arena ? "auto, MACSEEK_AUTO_ARENA=1" : "legacy, default", rec_ws / 1073741824.0,
            budget.gpu_budget / 1073741824.0, model_ws / 1073741824.0, arena / 1073741824.0);
  }
  co.arena_bytes = arena;
  cache_ = std::make_unique<ExpertCache>(layout, co);
  P.mem_base = mem_status();
  if (o.verbose) {
    fprintf(stderr, "macseek: %s\n", ms0.str().c_str());
    fprintf(stderr, "macseek: %s\n", cache_->describe().c_str());
    fprintf(stderr, "macseek: arena %.1f GiB; after alloc: %s\n", arena / 1073741824.0, P.mem_base.str().c_str());
    fprintf(stderr, "macseek: model ready in %.1f s\n", t.ms() / 1000);
  }
}

bool validate_vl_spans(const VlSpan* vl_spans, int n_vl_spans, int chunk_offset, int chunk_n, int model_dim,
                       std::string* err) {
  if (n_vl_spans == 0) return true;
  if (!vl_spans || n_vl_spans < 0) {
    if (err) *err = "null or negative vl_spans";
    return false;
  }
  if (model_dim <= 0 || chunk_n < 0 || chunk_offset < 0 ||
      (int64_t)chunk_offset + (int64_t)chunk_n > (int64_t)INT_MAX) {
    if (err) *err = "invalid model_dim or chunk bounds for vl_spans";
    return false;
  }
  const size_t dim = (size_t)model_dim;
  int64_t prev_end = 0;
  for (int s = 0; s < n_vl_spans; s++) {
    const VlSpan& sp = vl_spans[s];
    if (sp.start < 0 || sp.len < 0) {
      if (err) *err = "negative start or length in VlSpan";
      return false;
    }
    const int64_t sp_start = (int64_t)sp.start;
    const int64_t sp_end = sp_start + (int64_t)sp.len;
    if (sp_end > (int64_t)INT_MAX) {
      if (err) *err = "VlSpan end exceeds INT_MAX";
      return false;
    }
    if (s > 0 && sp_start < prev_end) {
      if (err) *err = "overlapping or unsorted VlSpan entries";
      return false;
    }
    prev_end = sp_end;
    if (sp.len == 0) continue;
    if (!sp.embeds) {
      if (err) *err = "null embedding buffer in non-empty VlSpan";
      return false;
    }
    if ((size_t)sp.len > sp.embeds_len / dim) {
      if (err) {
        *err = "image embedding buffer length (" + std::to_string(sp.embeds_len) +
               " floats) is smaller than required (" + std::to_string((size_t)sp.len * dim) + " floats)";
      }
      return false;
    }
  }
  return true;
}

void Model::reset() {
  p_->pre.clear();
  p_->pred_adapt.reset();
  attn::reset(p_->ast);
  hasher_->reset();
  pos_ = 0;
  kv_epoch_++;
}

int32_t Model::prefill_chunks(const int32_t* toks, int n, float* logits_all, float* logits_last,
                              float temperature, uint64_t seed, TopKOut* topk_out, int topk_k,
                              const VlSpan* vl_spans, int n_vl_spans) {
  if (n_vl_spans != 0) {
    std::string vl_err;
    if (!validate_vl_spans(vl_spans, n_vl_spans, 0, n, cfg_.dim, &vl_err)) {
      fprintf(stderr, "macseek: invalid vl_spans: %s\n", vl_err.c_str());
      return -1;
    }
  }
  int32_t next = -1;
  for (int i = 0; i < n; i += o_.max_chunk) {
    int m = std::min(o_.max_chunk, n - i);
    bool last = i + m == n;
    next_toks_ = (last || n_vl_spans > 0) ? nullptr : toks + i + m;
    next_n_ = (last || n_vl_spans > 0) ? 0 : std::min(o_.max_chunk, n - i - m);
    next = forward(toks + i, m,
                   logits_all ? logits_all + (size_t)i * cfg_.vocab : nullptr,
                   last ? logits_last : nullptr,
                   (last || topk_out) ? temperature : 0.f,
                   last ? seed : 0,
                   last ? topk_out : nullptr,
                   last ? topk_k : 0,
                   vl_spans, n_vl_spans, i);
    if (next < 0) {
      next_toks_ = nullptr; next_n_ = 0;
      return -1;
    }
    // Scan-resistant expert cache across chunks (MACSEEK_PF_PIN=1): pin hot resident experts per class, scaled by
    // the number of layers in each class so multi-class models (e.g. 1214's 8 quant combos) pin in every class.
    static const bool pf_pin = env_int("MACSEEK_PF_PIN", 1) != 0;
    static const bool pf_pin_bal = env_int("MACSEEK_PF_PIN_BALANCED", 1) != 0;
    static const bool pf_pin_flat = getenv("MACSEEK_PF_PIN_FREE") != nullptr;
    static const int pf_pin_free = (int)env_int("MACSEEK_PF_PIN_FREE", 1200);
    static const int pf_pin_free_pl = (int)env_int("MACSEEK_PF_PIN_FREE_PER_LAYER", 30);
    static const int pf_pin_min = (int)env_int("MACSEEK_PF_PIN_MIN_CLASS", 320);
    if (pf_pin && !pf_pin_bal && m >= 1024) {
      pinned_ += pf_pin_flat ? cache_->pin_resident(pf_pin_free) : cache_->pin_resident_per_layer(pf_pin_free_pl, pf_pin_min);
    }
    if (progress_) progress_(i + m, n);
  }
  next_toks_ = nullptr; next_n_ = 0;
  return next;
}

int32_t Model::prefill(const int32_t* toks, int n, float* logits_all, float* logits_last,
                       const VlSpan* vl_spans, int n_vl_spans,
                       float temperature, uint64_t seed) {
  return prefill_chunks(toks, n, logits_all, logits_last, temperature, seed, nullptr, 0, vl_spans, n_vl_spans);
}

int32_t Model::prefill_topk(const int32_t* toks, int n, int k, float temperature, TopKOut& out,
                            const VlSpan* vl_spans, int n_vl_spans) {
  return prefill_chunks(toks, n, nullptr, nullptr, temperature, 0, &out, k, vl_spans, n_vl_spans);
}

int32_t Model::decode(int32_t tok, float* logits, float temperature, uint64_t seed) {
  if (pinned_) { cache_->unpin_resident(); pinned_ = 0; }
  return forward(&tok, 1, nullptr, logits, temperature, seed);
}

int32_t Model::decode_topk(int32_t tok, int k, float temperature, TopKOut& out) {
  if (pinned_) { cache_->unpin_resident(); pinned_ = 0; }
  return forward(&tok, 1, nullptr, nullptr, temperature, 0, &out, k);
}

const float* Model::last_logits() const {
  if (!p_ || !p_->logits) return nullptr;
  return (const float*)p_->logits.cpu() + p_->last_logits_offset;
}

// ------------------------------------------------------------------------------------------------------------------
int32_t Model::forward(const int32_t* toks, int n, float* logits_all, float* logits_last, float temperature, uint64_t seed,
                       TopKOut* topk_out, int topk_k,
                       const VlSpan* vl_spans, int n_vl_spans, int chunk_offset) {
  auto& P = *p_;
  Timer tt;
  const int start = pos_;
  const int V = cfg_.vocab;
  if (logits_all && n > o_.max_logits_rows) { fprintf(stderr, "macseek: logits_all needs n <= %d\n", o_.max_logits_rows); abort(); }
  if (logits_all) {
    const size_t need = (size_t)n * V * 4;
    if (P.logits.size < need) {
      Device::get().release(P.logits);
      P.logits = Device::get().alloc((size_t)std::max(o_.max_logits_rows, n) * V * 4, "logits");
    }
  }
  const size_t emb_rb = (size_t)te_->row_bytes();
  const size_t eng_rb = (size_t)ef_->row_bytes();
  const int emb_type = (int)te_->type();
  const int eng_type = (int)ef_->type();

  // ---- Optional VL image-span intersection with this chunk [chunk_offset .. chunk_offset + n) ----
  int n_vl_chunk = 0;
  std::vector<uint8_t> eng_mask_u8;  // 1 = text, 0 = image token (DEAD for EngramHasher)
  if (n_vl_spans != 0) {
    std::string vl_err;
    if (!validate_vl_spans(vl_spans, n_vl_spans, chunk_offset, n, cfg_.dim, &vl_err)) {
      fprintf(stderr, "macseek: invalid vl_spans: %s\n", vl_err.c_str());
      return -1;
    }
    const size_t dim = (size_t)cfg_.dim;
    const int64_t chunk_lo = (int64_t)chunk_offset;
    const int64_t chunk_hi = chunk_lo + (int64_t)n;
    for (int s = 0; s < n_vl_spans; s++) {
      const int64_t sp_lo = (int64_t)vl_spans[s].start;
      const int64_t sp_hi = sp_lo + (int64_t)vl_spans[s].len;
      const int64_t lo = std::max(chunk_lo, sp_lo);
      const int64_t hi = std::min(chunk_hi, sp_hi);
      if (hi > lo) n_vl_chunk += (int)(hi - lo);
    }
    if (n_vl_chunk > 0) {
      const size_t need_emb = (size_t)n_vl_chunk * dim * sizeof(float);
      if (P.vl_emb.size < need_emb) {
        if (P.vl_emb) Device::get().release(P.vl_emb);
        P.vl_emb = Device::get().alloc(need_emb, "vl_emb", true);
      }
      uint8_t* vmask = (uint8_t*)P.vl_mask.cpu();
      int32_t* vpos = (int32_t*)P.vl_pos.cpu();
      float* vemb = (float*)P.vl_emb.cpu();
      memset(vmask, 0, (size_t)n);
      eng_mask_u8.assign((size_t)n, 1);
      int k = 0;
      for (int s = 0; s < n_vl_spans; s++) {
        const int64_t sp_lo = (int64_t)vl_spans[s].start;
        const int64_t sp_hi = sp_lo + (int64_t)vl_spans[s].len;
        const int64_t lo = std::max(chunk_lo, sp_lo);
        const int64_t hi = std::min(chunk_hi, sp_hi);
        for (int64_t p = lo; p < hi; p++) {
          const int t = (int)(p - chunk_lo);
          const int src_row = (int)(p - sp_lo);
          vmask[t] = 1;
          eng_mask_u8[(size_t)t] = 0;
          vpos[k] = t;
          memcpy(vemb + (size_t)k * dim, vl_spans[s].embeds + (size_t)src_row * dim, dim * sizeof(float));
          k++;
        }
      }
    }
  }
  const bool has_vl = n_vl_chunk > 0;

  // ---- CPU: engram hashes + rows (async), token embedding rows ----
  Timer te;
  // Engram rows depend only on token ids. A multi-chunk prefill fetches chunk i+1's rows while chunk i computes
  // (MACSEEK_ENGRAM_AHEAD=0 disables): the hasher state after chunk i is known before chunk i runs.
  static const bool engram_ahead = env_int("MACSEEK_ENGRAM_AHEAD", 1) != 0;
  static const bool engram_split_sync = env_int("MACSEEK_ENGRAM_SPLIT_SYNC", 0) != 0;
  auto launch = [&](const int32_t* tk, int m, const EngramHasher::State* from, int b, EngramFetcher::Ticket& t0,
                    EngramFetcher::Ticket& t1, const uint8_t* mask_u8 = nullptr) -> EngramHasher::State {
    std::vector<uint32_t> hs((size_t)m * 48);
    std::unique_ptr<bool[]> bmask;
    if (mask_u8) {
      bmask = std::make_unique<bool[]>((size_t)m);
      for (int t = 0; t < m; t++) bmask[t] = mask_u8[t] != 0;
    }
    EngramHasher::State next_st;
    if (from) next_st = hasher_->hash_from(*from, tk, m, hs.data(), bmask.get());
    else { hasher_->hash(tk, m, hs.data(), bmask.get()); next_st = hasher_->state(); }
    std::vector<uint64_t> r0((size_t)m * 24), r1((size_t)m * 24);
    for (int t = 0; t < m; t++)
      for (int c = 0; c < 24; c++) { r0[t * 24 + c] = hs[t * 48 + c]; r1[t * 24 + c] = hs[t * 48 + 24 + c]; }
    char* dst = (char*)P.erow_b[b].cpu();
    t0 = ef_->fetch(r0.data(), r0.size(), dst);
    t1 = ef_->fetch(r1.data(), r1.size(), dst + (size_t)m * 24 * eng_rb);
    return next_st;
  };
  EngramFetcher::Ticket tk0, tk1;
  if (!has_vl && P.epend.active && P.epend.toks == toks && P.epend.n == n && P.epend.pos == pos_) {
    P.erow_cur = P.epend.b; tk0 = P.epend.t0; tk1 = P.epend.t1;
    if (engram_split_sync) {
      hasher_->set_state(P.epend.next_state);
    } else {
      std::vector<uint32_t> tmp((size_t)n * 48);
      hasher_->hash(toks, n, tmp.data());   // advance the streaming state
    }
  } else {
    if (P.epend.active) { P.epend.t0.wait(); P.epend.t1.wait(); }   // stale prefetch: let it finish (buffer reuse)
    P.erow_cur = 0;
    launch(toks, n, nullptr, 0, tk0, tk1, has_vl ? eng_mask_u8.data() : nullptr);
  }
  P.epend.active = false;
  P.erow = P.erow_b[P.erow_cur];
  te_->fetch(toks, n, P.embrows.cpu());

  const bool dec = (n == 1) && !has_vl;
  static const bool tbl_mode = env_int("MACSEEK_DEC_TABLE", 1) != 0;
  static const bool dec_layer_mod = env_int("MACSEEK_DEC_LAYER", 1) != 0;
  static const bool force2 = env_int("MACSEEK_PROF_FORCE", 0) == 2;
  const bool dec_tbl = dec && tbl_mode && !force2;
  const bool use_dmod = dec_tbl && dec_layer_mod;
  static const DecOptions dopt_cached = [&] { DecOptions o = DecOptions::from_env(); o.actq_out = o_.actq_out; return o; }();
  static const bool dec_engram_overlap_flag = env_int("MACSEEK_DEC_ENGRAM_OVERLAP", 1) != 0;
  static const bool scr_alias = env_int("MACSEEK_SCRATCH_ALIAS", 1) != 0;
  static const bool lazy_on = env_int("MACSEEK_LAZY_EKV", 1) != 0;
  const bool lazy_ekv = scr_alias && lazy_on && n > 1;   // prefill: each engram layer's kv computed right before that layer
  const bool eng_dbg = getenv("MACSEEK_DBG_HASH") || getenv("MACSEEK_DBG_EROW") || getenv("MACSEEK_DBG_DUMP");
  const bool dec_engram_overlap = use_dmod && dec_engram_overlap_flag && !eng_dbg;
  const bool dec_engram_split = engram_split_sync && dec_engram_overlap && dopt_cached.engram_bg == 0;
  const bool pf_engram_split = engram_split_sync && !dec && lazy_ekv && !eng_dbg;
  if (!dec_engram_overlap && !pf_engram_split) {
    tk0.wait(); tk1.wait();
  }
  if (getenv("MACSEEK_DBG_HASH")) {
    auto fnv = [](const void* p, size_t nb) { uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < nb; i++) h = (h ^ ((const uint8_t*)p)[i]) * 1099511628211ull; return h; };
    fprintf(stderr, "dbg-hash: n %d embrows %016llx erow %016llx toks %016llx\n", n, (unsigned long long)fnv(P.embrows.cpu(), (size_t)n * emb_rb),
            (unsigned long long)fnv(P.erow.cpu(), (size_t)2 * n * 24 * eng_rb), (unsigned long long)fnv(toks, (size_t)n * 4));
  }
  if (const char* dp = getenv("MACSEEK_DBG_DUMP"); dp && n == 1 && getenv("MACSEEK_DBG_EROW")) {
    FILE* f = fopen((std::string(dp) + ".erow").c_str(), "ab");
    fwrite(toks, 4, 1, f);
    std::vector<uint32_t> hs(48); EngramHasher::State st0 = hasher_->state();
    fwrite(&st0, sizeof st0, 1, f);
    fwrite(P.erow.cpu(), 1, 2 * 24 * eng_rb, f);
    fwrite(P.embrows.cpu(), 1, emb_rb, f);
    fclose(f);
  }
  if (engram_ahead && next_toks_ && next_n_ > 0) {
    EngramHasher::State st = hasher_->state();
    const int b = 1 - P.erow_cur;
    P.epend.next_state = launch(next_toks_, next_n_, &st, b, P.epend.t0, P.epend.t1);
    P.epend.active = true; P.epend.toks = next_toks_; P.epend.n = next_n_; P.epend.pos = pos_ + n; P.epend.b = b;
  }
  double engram_ms = te.ms();

  Buffer h = P.h.sub(0, (size_t)n * 20480 * 4);
  double wait_ms = 0, exp_ms = 0, gpu_ms = 0, moe_gpu_ms = 0, route_ms = 0;
  long experts_used = 0, groups_run = 0;
  const LayerStats st0 = cache_->total_stats();

  const Buffer edeq_use = dec ? P.dec_edeq : P.edeq;
  const Buffer oa_use = dec ? P.dec_oa : P.oa;
  Buffer ekv_l[2];
  for (int s = 0; s < 2; s++)
    ekv_l[s] = dec ? P.dec_ekv.sub((size_t)s * 25600 * 4, 25600 * 4)
             : lazy_ekv ? P.ekv.sub(0, (size_t)n * 25600 * 4)
             : P.ekv.sub((size_t)s * P.maxn * 25600 * 4, (size_t)n * 25600 * 4);
  DecCtx dctx;
  if (use_dmod) {
    dctx.cfg = &cfg_; dctx.L = &P.L; dctx.pred_w = &P.pred_w; dctx.ast = &P.ast; dctx.asc = &P.asc; dctx.o = dopt_cached;
    dctx.engram_type = eng_type; dctx.engram_row_bytes = (uint32_t)eng_rb;
    DecBufs& B = dctx.B;
    B.h = h; B.h2 = P.h.sub(20480 * 4, 20480 * 4);   // decode uses row 0 of P.h; row 1 = ping-pong state
    B.x = P.x; B.sub = P.sub; B.mixA = P.mixA; B.mixF = P.mixF; B.mix_ident = P.mix_ident;
    B.qa = P.qa; B.qrn = P.qrn; B.q = P.q; B.kv = P.kv; B.ckv = P.ckv; B.cgate = P.cgate; B.iq = P.iq; B.iw = P.iw;
    B.aout = P.aout; B.oa = oa_use; B.rids = P.rids; B.rw = P.rw; B.plog = P.plog;
    B.ekv[0] = ekv_l[0]; B.ekv[1] = ekv_l[1]; B.moe_scratch = P.moe_dec_scratch; B.edeq = edeq_use;
    dctx.hcur = 0;
  }
  static const bool pre_encode_on = env_int("MACSEEK_DEC_PRE_ENCODE", 1) != 0;
  static const char* dbg_path_pre = getenv("MACSEEK_DBG_DUMP");
  // VL chunks always inject embeddings/gates in the fresh encode path below, never via the pre-encoded decode CB.
  const bool can_use_pre = pre_encode_on && use_dmod && !dbg_path_pre && !has_vl && P.pre.enc && P.pre.pos == start &&
                           P.pre.engram_overlap == dec_engram_overlap && P.pre.engram_split == dec_engram_split && P.erow_cur == 0;
  if (!can_use_pre) P.pre.clear();

  std::unique_ptr<Enc> e;
  if (!can_use_pre) {
    e = std::make_unique<Enc>();
    arch::encode_embed(*e, emb_type, P.embrows, (uint32_t)emb_rb, h, n, 4);
    if (has_vl) {
      e->barrier();
      arch::encode_vl_embed(*e, h, P.vl_emb, P.vl_pos, n_vl_chunk, 4);
    }
    e->barrier();   // the layer-0 hc step reads h (with lazy engram kv nothing else separates them)
    // layer-0 attention mix_prev = identity (pre = [1,0,0,0])
    if (!use_dmod) {
      float* mf = (float*)P.mixF.cpu();
      for (int t = 0; t < n; t++) arch::fill_identity_mix(mf + t * 24);
    }
    if (use_dmod) {
      if (!dec_engram_overlap) encode_dec_prologue(*e, dctx, P.erow.sub(0, 2 * 24 * eng_rb));
    } else
    for (int s = 0; s < 2 && !lazy_ekv; s++) {
      const int l = cfg_.engram_layers[s];
      arch::encode_engram_rows(*e, eng_type, P.erow.sub((size_t)s * n * 24 * eng_rb, (size_t)n * 24 * eng_rb),
                               (uint32_t)eng_rb, edeq_use, n * 24);
      e->barrier();
      linear(*e, P.L[l].engram_kv, edeq_use, ekv_l[s], n);
      e->barrier();
    }
  }

  static const int pf_prefetch_min = (int)env_int("MACSEEK_PF_PREFETCH", 1) ? (int)env_int("MACSEEK_PF_PREFETCH_MIN", 1024) : 1 << 30;
  // Number of experts of layer l+1 to prefetch during layer l's final MoE group + layer l+1's attention.
  // Issuing all 384 at the start of layer l thrashes unpinned slots against layer l's own groups (1214: 47% wasted!).
  // Set MACSEEK_PF_LEAD=384 to restore the old start-of-layer full prefetch.
  static const int pf_lead = (int)env_int("MACSEEK_PF_LEAD", 256);
  static const bool pf_lead_early = env_int("MACSEEK_PF_LEAD_EARLY", 0) != 0;
  // Prefill waits for expert reads on the CPU: a GPU command buffer blocked on an I/O event for long trips the GPU
  // watchdog ("GPU Timeout Error"). MACSEEK_PF_GPU_WAIT=1 restores GPU-side waits. MACSEEK_CPU_WAIT_IO=1 also makes
  // decode wait on the CPU (profiling: GPU times are only valid for command buffers without event waits).
  static const bool cpu_wait_io = env_int("MACSEEK_PF_GPU_WAIT", 0) == 0;
  static const bool dec_cpu_wait = env_int("MACSEEK_CPU_WAIT_IO", 0) != 0;
  // prefill: prefetch only the union of each token's predicted top-k (layer l+1's router on layer l's FFN input)
  // instead of all 384 experts of layer l+1. MACSEEK_PF_PRED=0: prefetch everything (previous behaviour).
  static const bool pf_pred_env = env_int("MACSEEK_PF_PRED", 0) != 0;
  static const int pf_pred_max_n = (int)env_int("MACSEEK_PF_PRED_MAX_N", 0);
  // Predicted prefill prefetch can be limited to short chunks; larger chunks keep the full-expert path.
  const bool pf_pred = pf_pred_env && (pf_pred_max_n <= 0 || n <= pf_pred_max_n);
  static const int pf_pred_k = (int)env_int("MACSEEK_PF_PRED_K", 8);
  static const bool pred_on = env_int("MACSEEK_PRED", 1) != 0;   // decode next-layer expert prefetch (win: +9%)
  static const PrefetchEnvConfig pf_env = PrefetchEnvConfig::from_env();
  static const int pred_k2 = (int)env_int("MACSEEK_PRED_K2", 0);    // optional smaller K for d >= 2 lookahead
  static const int pred_depth = std::min(4, (int)env_int("MACSEEK_PRED_DEPTH", 1));
  static const float pred_adapt_thresh = (float)env_f("MACSEEK_PRED_ADAPT_THRESH", 0.0);
  static const int pred_k_min = (int)env_int("MACSEEK_PRED_K_MIN", 0);
  static const int pred_k_max = std::min(Impl::kPredTrackMax, (int)env_int("MACSEEK_PRED_K_MAX", 8));
  static const float pred_margin = (float)env_f("MACSEEK_PRED_MARGIN", -1.0);
  static const float lfu_cost_alpha = (float)env_f("MACSEEK_LFU_COST_ALPHA", 0.0);
  static const float pred_bias_alpha = (float)env_f("MACSEEK_PRED_BIAS_ALPHA", 0.15);
  static const bool l0_pred_on = env_int("MACSEEK_L0_PRED", 1) != 0;
  static const bool pred_dbg = env_int("MACSEEK_PRED_DBG", 0) != 0;
  const bool pred_track = pred_adapt_thresh > 0.f || lfu_cost_alpha > 0.f || pred_dbg;
  auto pf_policy_for = [&](int layer) {
    const uint64_t slot_bytes = cache_->classes()[cache_->layer_class(layer)].slot_bytes;
    return resolve_prefetch_policy(pf_env, slot_bytes);
  };
  auto prefetch_predicted = [&](int l) {
    for (int d = 1; d <= pred_depth && l + d < cfg_.n_layers; d++) {
      const int tgt_l = l + d;
      const PrefetchPolicy pf_pol = pf_policy_for(tgt_l);
      const float* lg = (const float*)P.plog.cpu() + (d - 1) * 384;
      const float* bias = (const float*)P.L[tgt_l].bias.b.cpu();
      const float* bema = (d == 1 && pred_bias_alpha > 0.f) ? P.pred_adapt.bias_ema[l + 1] : nullptr;
      if (bema) {
        memcpy(P.pred_adapt.last_plog[l + 1], lg, 384 * sizeof(float));
        P.pred_adapt.has_plog[l + 1] = true;
      }
      std::pair<float, int> sc[384];
      for (int x = 0; x < 384; x++) {
        float v = bema ? (lg[x] + bema[x]) : lg[x];
        float sp = v > 20.f ? v : std::log1p(std::exp(v));
        sc[x] = {std::sqrt(sp) + bias[x], x};
      }
      const int k_base = (d > 1 && pred_k2 > 0) ? pred_k2 : ((d == 1 && pred_adapt_thresh > 0.f) ? pred_k_max : pf_pol.pred_k);
      const int k_sort = std::min(384, std::max({k_base, (d == 1 && pred_track) ? pred_k_max : 0, pred_margin >= 0.f ? 7 : 0}));
      std::partial_sort(sc, sc + k_sort, sc + 384, [](auto& a, auto& b) { return a.first > b.first; });
      if (d == 1 && pred_track) {
        const int tc = std::min(pred_k_max, Impl::kPredTrackMax);
        P.pred_adapt.last_cnt[l + 1] = tc;
        for (int r = 0; r < tc; r++) P.pred_adapt.last_ids[l + 1][r] = sc[r].second;
      }
      int ids[384];
      int cnt = 0;
      const float cut_ref = pred_margin >= 0.f ? sc[6].first : 0.f;
      const int klim = std::min(k_base, 384);
      for (int r = 0; r < klim; r++) {
        if (d == 1 && r >= pred_k_min) {
          if (pred_adapt_thresh > 0.f && P.pred_adapt.rank_acc[l + 1][r] < pred_adapt_thresh) continue;
          if (pred_margin >= 0.f && (sc[r].first - cut_ref) < pred_margin) continue;
        }
        ids[cnt++] = sc[r].second;
      }
      if (cnt > 0) cache_->prefetch(tgt_l, ids, cnt, d == 1 ? pf_pol.pred_max_miss : 0);
    }
  };
  static std::vector<int> all_ids = [] { std::vector<int> v(384); for (int i = 0; i < 384; i++) v[i] = i; return v; }();
  // Attention side of layer l for this call: hc boundary (+engram), attention, hc boundary into the FFN, router,
  // and zeroing of `sub` (the MoE accumulates into it). Encodes into E; no commit.
  static const bool dbg_on = getenv("MACSEEK_DBG_DUMP") != nullptr;
  static const bool dbg_pf_on = getenv("MACSEEK_DBG_PF") != nullptr;
  static const PrefillFuseOpts pf_fuse = PrefillFuseOpts::from_env();
  static const bool pf_x16 = env_int("MACSEEK_PF_X16", 1) != 0;
  auto dbg_pt = [&](Enc& E, int l, int pt, Buffer src, uint32_t cnt) {   // diagnostics: checkpoint inside layers 0..2
    if (!((dbg_on && n == 1) || (dbg_pf_on && n > 1)) || l > 2) return;
    static void* pso_dbg = Device::get().pipeline("dbg_copy");
    E.barrier();
    E.set_pipeline(pso_dbg); E.set_buffer(0, src); E.set_buffer(1, P.dbg2.sub(((size_t)l * 8 + pt) * 32768 * 4, (size_t)cnt * 4));
    E.set_value(2, cnt); E.dispatch_threads(cnt, 1, 1, 256); E.barrier();
  };
  auto encode_attn_side = [&](Enc& E, int l) {
    if (use_dmod) { encode_dec_attn_side(E, dctx, l, start); return; }
    LayerW& L = P.L[l];
    const bool fuse_hc_x16 = pf_fuse.hc_norm && pf_x16 && n > mvn_max();
    const Buffer x16_att = P.aout.sub(0, (size_t)n * 5120 * 2);
    // ---- hyper-connection boundary into attention (+ engram) ----
    if (cfg_.is_engram(l)) {
      if (lazy_ekv) {
        const int se = l == cfg_.engram_layers[0] ? 0 : 1;
        if (pf_engram_split) {
          Timer tw_e;
          if (se == 0) tk0.wait();
          else tk1.wait();
          engram_ms += tw_e.ms();
        }
        E.barrier();
        arch::encode_engram_rows(E, eng_type, P.erow.sub((size_t)se * n * 24 * eng_rb, (size_t)n * 24 * eng_rb),
                                 (uint32_t)eng_rb, P.edeq, n * 24);
        E.barrier();
        linear(E, L.engram_kv, P.edeq, ekv_l[se], n);
        E.barrier();
      }
      { Buffer kvb0 = l == cfg_.engram_layers[0] ? ekv_l[0] : ekv_l[1];
        dbg_pt(E, l, 3, kvb0, 25600); dbg_pt(E, l, 4, h, 20480); dbg_pt(E, l, 6, P.mixF, 24); }
      arch::HcStep a; a.h_in = h; a.h_out = h; a.x_sub = P.sub; a.mix_prev = P.mixF; a.n = n;
      arch::encode_hc_step(E, a, P.asc); E.barrier();
      Buffer kvb = l == cfg_.engram_layers[0] ? ekv_l[0] : ekv_l[1];
      arch::encode_engram_gate(E, h, kvb, L.engram_gate.b, n, P.asc, {}, has_vl ? P.vl_mask : Buffer{}); E.barrier();
      arch::HcStep c; c.h_in = h; c.h_out = h; c.mix_prev = P.mixF; c.fn = L.hc_attn_fn.b; c.scale = L.hc_attn_scale.b;
      c.base = L.hc_attn_base.b; c.mix_out = P.mixA; c.norm_w = L.attn_norm.b;
      if (fuse_hc_x16) { c.x_out = dbg_pf_on ? P.x : Buffer{}; c.x_out16 = x16_att; }
      else { c.x_out = P.x; }
      c.n = n;
      arch::encode_hc_step(E, c, P.asc); E.barrier();
    } else {
      if (l == 0) { dbg_pt(E, 0, 3, h, 20480); dbg_pt(E, 0, 4, P.mixF, 24); }
      arch::HcStep a; a.h_in = h; a.h_out = h; if (l > 0) a.x_sub = P.sub; a.mix_prev = P.mixF;
      a.fn = L.hc_attn_fn.b; a.scale = L.hc_attn_scale.b; a.base = L.hc_attn_base.b; a.mix_out = P.mixA;
      a.norm_w = L.attn_norm.b;
      if (fuse_hc_x16) { a.x_out = dbg_pf_on ? P.x : Buffer{}; a.x_out16 = x16_att; }
      else { a.x_out = P.x; }
      a.n = n;
      arch::encode_hc_step(E, a, P.asc); E.barrier();
    }
    dbg_pt(E, l, 0, P.x, 5120);
    // ---- attention projections ----
    const bool kvsrc = cfg_.is_kv_source(l), idxsrc = cfg_.is_index_source(l);
    if (pf_x16 && n > mvn_max()) {
      // Convert P.x once into dead P.aout scratch (40 MB vs 512 MB; P.aout unused until attn::encode_layer below)
      // instead of 2-5x via linear()->encode_matmul's shared mm_scratch + barriers.
      const Buffer x16 = x16_att;
      if (!fuse_hc_x16) { q::encode_f32_to_f16(E, P.x, x16, (size_t)n * 5120); E.barrier(); }
      q::MatmulHItem grp_a[5];
      int na = 0;
      grp_a[na++] = {L.q_a.t, L.q_a.b, L.q_a.rows, L.q_a.cols, x16, P.qa};
      grp_a[na++] = {L.kv.t, L.kv.b, L.kv.rows, L.kv.cols, x16, P.kv};
      if (kvsrc) {
        grp_a[na++] = {L.c_kv.t, L.c_kv.b, L.c_kv.rows, L.c_kv.cols, x16, P.ckv};
        if (L.c_gate) grp_a[na++] = {L.c_gate.t, L.c_gate.b, L.c_gate.rows, L.c_gate.cols, x16, P.cgate};
      }
      if (idxsrc) grp_a[na++] = {L.idx_proj.t, L.idx_proj.b, L.idx_proj.rows, L.idx_proj.cols, x16, P.iw};
      q::encode_matmul_h_batch(E, grp_a, na, n);
      E.barrier();
      const Buffer qrn16 = P.aout.sub(0, (size_t)n * 1280 * 2);
      if (pf_fuse.hc_norm) {
        arch::encode_rmsnorm(E, P.qa, L.q_a_norm.b, qrn16, n, 1280, cfg_.norm_eps, 0, 0, true); E.barrier();
      } else {
        arch::encode_rmsnorm(E, P.qa, L.q_a_norm.b, P.qrn, n, 1280, cfg_.norm_eps); E.barrier();
        q::encode_f32_to_f16(E, P.qrn, qrn16, (size_t)n * 1280); E.barrier();
      }
      q::MatmulHItem grp_b[2];
      int nb = 0;
      grp_b[nb++] = {L.q_b.t, L.q_b.b, L.q_b.rows, L.q_b.cols, qrn16, P.q};
      if (idxsrc) grp_b[nb++] = {L.idx_qb.t, L.idx_qb.b, L.idx_qb.rows, L.idx_qb.cols, qrn16, P.iq};
      q::encode_matmul_h_batch(E, grp_b, nb, n);
      E.barrier();
    } else {
      linear(E, L.q_a, P.x, P.qa, n);
      linear(E, L.kv, P.x, P.kv, n);
      if (kvsrc) { linear(E, L.c_kv, P.x, P.ckv, n); if (L.c_gate) linear(E, L.c_gate, P.x, P.cgate, n); }
      if (idxsrc) linear(E, L.idx_proj, P.x, P.iw, n);
      E.barrier();
      arch::encode_rmsnorm(E, P.qa, L.q_a_norm.b, P.qrn, n, 1280, cfg_.norm_eps); E.barrier();
      linear(E, L.q_b, P.qrn, P.q, n);
      if (idxsrc) linear(E, L.idx_qb, P.qrn, P.iq, n);
      E.barrier();
    }
    const bool direct_attn_f16 = use_direct_attn_f16(pf_fuse, n, mvn_max(), attn::pf_folded_active(P.ast, n),
                                                     o_.actq_out, dbg_pf_on);
    const Buffer aout_f16 = P.aout.sub(0, (size_t)n * 32768 * 2);
    attn::LayerIO io; io.layer = l; io.q = P.q; io.kv = P.kv; io.kv_norm = L.kv_norm.b; io.sinks = L.sinks.b;
    io.out = direct_attn_f16 ? aout_f16 : P.aout;
    io.out_f16 = direct_attn_f16;
    if (kvsrc) { io.c_kv = P.ckv; io.c_gate = L.c_gate ? P.cgate : Buffer{}; io.c_norm = L.c_norm.b; io.idx_wk = L.idx_k.b; io.idx_knorm = L.idx_knorm.b; }
    if (idxsrc) { io.idx_q = P.iq; io.idx_w = P.iw; }
    dbg_pt(E, l, 1, P.q, 32768); dbg_pt(E, l, 2, P.kv, 512);
    if (idxsrc) { dbg_pt(E, l, 3, P.iq, 4096); dbg_pt(E, l, 4, P.iw, 32); }
    attn::encode_layer(E, P.ast, io, start, n);
    dbg_pt(E, l, 5, P.aout, 32768);
    if (idxsrc || cfg_.is_kv_source(l)) dbg_pt(E, l, 6, P.ast.topk, 512);
    if (o_.actq_out) { attn::encode_quant_sim(E, P.aout, (uint32_t)(n * 32768), 0); E.barrier(); }
    // wo_a (block-diagonal, 8 groups) then wo_b
    if (n <= mvn_max()) {
      if (n == 1) q::encode_matvec(E, L.o_a.t, L.o_a.b, 8192, 4096, P.aout, oa_use, false, 8);
      else q::encode_matvec_n(E, L.o_a.t, L.o_a.b, 8192, 4096, P.aout, oa_use, n, false, 8);
      E.barrier();
      linear(E, L.o_b, oa_use, P.sub, n); E.barrier();
    } else if (pf_fuse.woa) {
      const Buffer aout16_use = direct_attn_f16 ? aout_f16 : P.aout16;
      if (!direct_attn_f16) {
        q::encode_f32_to_f16(E, P.aout, P.aout16, (size_t)n * 32768); E.barrier();
      }
      const size_t rb = (size_t)L.o_a.b.size / 8192;  // bytes per weight row
      q::MatmulHItem grp_c[8];
      for (int g = 0; g < 8; g++)
        grp_c[g] = {L.o_a.t, L.o_a.b.sub((size_t)g * 1024 * rb, 1024 * rb), 1024, 4096,
                    aout16_use.sub((size_t)g * 4096 * 2, (size_t)n * 32768 * 2 - (size_t)g * 4096 * 2),
                    oa_use.sub((size_t)g * 1024 * 2, (size_t)n * 8192 * 2 - (size_t)g * 1024 * 2),
                    false, 32768, 8192, true};
      q::encode_matmul_h_batch(E, grp_c, 8, n);
      E.barrier();
      q::encode_matmul_h(E, L.o_b.t, L.o_b.b, L.o_b.rows, L.o_b.cols,
                         oa_use.sub(0, (size_t)n * 8192 * 2), P.sub, n);
      E.barrier();
    } else {
      q::encode_f32_to_f16(E, P.aout, P.aout16, (size_t)n * 32768); E.barrier();
      const size_t rb = (size_t)L.o_a.b.size / 8192;  // bytes per weight row
      q::MatmulHItem grp_c[8];
      for (int g = 0; g < 8; g++)
        grp_c[g] = {L.o_a.t, L.o_a.b.sub((size_t)g * 1024 * rb, 1024 * rb), 1024, 4096,
                    P.aout16.sub((size_t)g * 4096 * 2, (size_t)n * 32768 * 2 - (size_t)g * 4096 * 2),
                    P.otmp.sub((size_t)g * n * 1024 * 4, (size_t)n * 1024 * 4), false, 32768};
      q::encode_matmul_h_batch(E, grp_c, 8, n);
      E.barrier();
      uint32_t a4[4] = {(uint32_t)n, 8, 1024 / 4, 0};
      e->set_pipeline("m_ungroup"); e->set_buffer(0, P.otmp); e->set_buffer(1, oa_use); e->set_bytes(2, a4, sizeof a4);
      e->dispatch_threads(1024 / 4, n, 8, 64, 1, 1);
      E.barrier();
      linear(E, L.o_b, oa_use, P.sub, n); E.barrier();
    }
    dbg_pt(E, l, 7, P.sub, 5120);
    // ---- hyper-connection boundary into the FFN ----
    const bool direct_ffn_f16 = use_direct_ffn_f16(pf_fuse, dec, n, mvn_max(), dbg_pf_on, dbg_pf_on);
    const Buffer x_f16 = P.x.sub(0, (size_t)n * 5120 * 2);
    {
      arch::HcStep a; a.h_in = h; a.h_out = h; a.x_sub = P.sub; a.mix_prev = P.mixA;
      a.fn = L.hc_ffn_fn.b; a.scale = L.hc_ffn_scale.b; a.base = L.hc_ffn_base.b; a.mix_out = P.mixF;
      a.norm_w = L.ffn_norm.b;
      if (direct_ffn_f16) { a.x_out = Buffer{}; a.x_out16 = x_f16; }
      else { a.x_out = P.x; }
      a.n = n;
      arch::encode_hc_step(E, a, P.asc); E.barrier();
    }
    // ---- router ----
    if (dec) {
      const bool bf16 = (bool)L.gate_inp_bf16;
      arch::encode_router_fused(E, P.x, bf16 ? L.gate_inp_bf16 : L.gate_inp.b, L.bias.b, P.rids, P.rw, P.asc, bf16);
      // next-layer expert prediction: layer l+1's router applied to this layer's (normed) FFN input
      // (logits only; the CPU picks the top pred_k by score+bias after the router handoff)
      if (pred_on)
        for (int d = 1; d <= pred_depth && l + d < cfg_.n_layers; d++) {
          static const bool pred_q8 = env_int("MACSEEK_PRED_Q8", 1) != 0;
          const W& g = pred_q8 ? P.pred_w[l + d] : P.L[l + d].gate_inp;
          q::encode_matvec(E, g.t, g.b, g.rows, g.cols, P.x, P.plog.sub((size_t)(d - 1) * 384 * 4, 384 * 4));
        }
    }
    else {
      const bool do_pf_pred = pf_pred && n >= pf_prefetch_min && l + 1 < cfg_.n_layers;
      if (pf_fuse.router && n > mvn_max()) {
        // When direct_ffn_f16 ran, P.x already holds F16; otherwise convert P.x once into dead P.aout scratch.
        const Buffer x16 = direct_ffn_f16 ? x_f16 : P.aout.sub(0, (size_t)n * 5120 * 2);
        if (!direct_ffn_f16) {
          q::encode_f32_to_f16(E, P.x, x16, (size_t)n * 5120);
          E.barrier();
        }
        q::MatmulHItem grp_r[2];
        int nr = 0;
        grp_r[nr++] = {L.gate_inp.t, L.gate_inp.b, L.gate_inp.rows, L.gate_inp.cols, x16, P.rlog};
        if (do_pf_pred) {
          const W& g1 = P.L[l + 1].gate_inp;
          grp_r[nr++] = {g1.t, g1.b, g1.rows, g1.cols, x16, P.plog_n};
        }
        q::encode_matmul_h_batch(E, grp_r, nr, n);
      } else {
        linear(E, L.gate_inp, P.x, P.rlog, n);
        if (do_pf_pred) linear(E, P.L[l + 1].gate_inp, P.x, P.plog_n, n);
      }
      E.barrier();
      if (has_vl && L.bias_vl)
        arch::encode_router_topk_vl(E, P.rlog, L.bias.b, L.bias_vl.b, P.vl_mask, P.rids, P.rw, n);
      else
        arch::encode_router_topk(E, P.rlog, L.bias.b, P.rids, P.rw, n);
    }
    E.barrier();
    if (!(pf_fuse.moe_overwrite && !dec && n > mvn_max()))
      fill(E, P.sub, (size_t)n * 5120);  // MoE accumulates into sub (sub was consumed by the hc step above)
  };

  const bool pipe = dec && env_int("MACSEEK_DEC_PIPE", 0) != 0;
  auto encode_head = [&](Enc& E) {
    const Buffer hh = use_dmod ? dec_cur_h(dctx) : h;
    arch::HcStep a; a.h_in = hh; a.h_out = hh; a.x_sub = P.sub; a.mix_prev = P.mixF; a.norm_w = P.out_norm.b; a.x_out = P.x; a.n = n;
    arch::encode_hc_step(E, a, P.asc); E.barrier();
    if (logits_all) {
      linear(E, P.head, P.x, P.logits, n); E.barrier();
      arch::encode_argmax(E, P.logits.sub((size_t)(n - 1) * V * 4, (size_t)V * 4), 1, V, P.amax_i, P.amax_v, P.asc, temperature, seed);
    } else {
      q::encode_matvec(E, P.head.t, P.head.b, P.head.rows, P.head.cols, P.x.sub((size_t)(n - 1) * 5120 * 4, 5120 * 4), P.logits, false);
      E.barrier();
      if (topk_out) {
        const int k = std::clamp(topk_k, 1, arch::kSampleK);
        arch::encode_topk(E, P.logits, 1, V, k, temperature > 0.f ? temperature : 1.f, P.topk_v, P.topk_i, P.topk_lse, P.asc);
      } else {
        arch::encode_argmax(E, P.logits, 1, V, P.amax_i, P.amax_v, P.asc, temperature, seed);
      }
    }
  };
  auto encode_moe_decode_layer = [&](Enc& E, const LayerW& L, const ExpertLease& lease) {
    q::MoeDecodeArgs m;
    m.t_gate_up = (QType)(int)lease.views[0].type[0]; m.t_down = (QType)(int)lease.views[0].type[2];
    m.n_routed = 6;
    for (int k = 0; k < 6; k++) m.slot[k] = q::ExpertSlot{lease.views[k].mat[0], lease.views[k].mat[1], lease.views[k].mat[2]};
    m.weights = P.rw; m.has_shared = true; m.t_shared = L.sh_gate.t;
    m.shared = q::ExpertSlot{L.sh_gate.b, L.sh_up.b, L.sh_down.b};
    m.x = P.x; m.y = P.sub; m.scratch = P.moe_dec_scratch;
    q::encode_moe_decode(E, m);
  };
  bool head_done = false;
  std::unique_ptr<Enc> e_cb1;
  std::unique_ptr<Enc> prev_moe_tail;
  ExpertLease dec_active_lease;
  std::vector<ExpertLease> dec_leases;
  static id<MTLEvent> pchain = [(__bridge id<MTLDevice>)Device::get().device() newEvent];
  static uint64_t pval = 0;
  // Each layer's expert-address table gets its own 1 KB (MACSEEK_TBL_STRIDE): with a packed table the GPU's read of
  // layer l's entries can pull the head of layer l+1's entries (same cache line) into its caches BEFORE the CPU has
  // written them -> stale expert addresses under timing pressure (observed: wrong output under GPU contention).
  static const size_t tbl_stride = (size_t)env_int("MACSEEK_TBL_STRIDE", 1024);
  if (dec_tbl) {
    static const bool tforce = env_int("MACSEEK_PROF_FORCE", 0) == 1;   // PROFILING ONLY
    static const int tforced[6] = {0, 1, 2, 3, 4, 5};
    // Table decode: the whole token is ONE command buffer. With MACSEEK_DEC_PRE_ENCODE=1, token t+1's body
    // (embed + layers 0..39) is pre-encoded during token t's ~2.1 ms encode_head GPU tail so commit happens in ~15 us.
    id<MTLDevice> dev = (__bridge id<MTLDevice>)Device::get().device();
    static id<MTLSharedEvent> rdy = [dev newSharedEvent];
    static id<MTLSharedEvent> go = [dev newSharedEvent];
    static id<MTLSharedEvent> go_dn = [dev newSharedEvent];
    static id<MTLSharedEvent> eng_ev = [dev newSharedEvent];
    static const bool dec_two_phase = env_int("MACSEEK_DEC_TWOPHASE", 1) != 0;
    static id<MTLFence> f_eng = [dev newFence];
    static uint64_t tb = 0, eng_seq = 0;
    uint64_t b0 = 0, ev_eng = 0, ev_eng1 = 0;
    if (can_use_pre) {
      b0 = P.pre.b0;
      ev_eng = P.pre.ev_eng;
      ev_eng1 = P.pre.ev_eng1;
      dctx.hcur = P.pre.hcur;
    } else {
      b0 = tb;
      tb += cfg_.n_layers;
      ev_eng = dec_engram_overlap ? ++eng_seq : 0;
      ev_eng1 = dec_engram_split ? ++eng_seq : ev_eng;
    }
    static const std::vector<Buffer> no_arena;
    const std::vector<Buffer>& arena = cache_->arena_resident() ? no_arena : cache_->buffers();
    // MACSEEK_DEC_SYNC (docs/modules/dec_sync.md): how the GPU hides the per-layer router handshake.
    //   event  (0, default): signal rdy; wait go; whole MoE. The GPU idles for the full round trip (~X 15 us GPU->CPU
    //          + CPU + Y 30-60 us CPU->GPU wake-up; bench/sync_probe).
    //   sgu    (1): the shared expert's gate/up runs between the rdy signal and the go wait (it does not depend on the
    //          routing), so the wait is usually already satisfied when the GPU reaches it. Bit-identical to event.
    //   shared (2): the whole shared expert (gate/up + down) runs in the gap: a bigger cover, but y = shared + routed is
    //          summed in a different order (not bit-identical; same math).
    // In sgu/shared the CPU also answers all-hit layers before the next-layer prefetch (off the critical path).
    // Gap work is ordered after the attention side and before the routed MoE by MTLFences: consecutive compute
    // encoders over untracked buffers are not ordered by themselves, and the go wait only orders work after it.
    static const int dsync = [] {
      const std::string v = env_str("MACSEEK_DEC_SYNC", "shared");
      if (v == "1" || v == "sgu") return 1;
      if (v == "2" || v == "shared") return 2;
      return 0;
    }();
    static id<MTLFence> f_att = [dev newFence];
    static id<MTLFence> f_gap = [dev newFence];
    auto ce_of = [](Enc& E) { return (__bridge id<MTLComputeCommandEncoder>)E.encoder(); };
    Timer tenc;
    static const char* dbg_path = getenv("MACSEEK_DBG_DUMP");   // diagnostics: per-layer x checkpoints + routing
    auto dbg_copy = [&](int slot, Buffer src) {
      static void* pso_dbg = Device::get().pipeline("dbg_copy");
      const uint32_t cnt = 5120;
      e->set_pipeline(pso_dbg); e->set_buffer(0, src); e->set_buffer(1, P.dbg.sub((size_t)slot * 5120 * 4, 5120 * 4));
      e->set_value(2, cnt); e->dispatch_threads(cnt, 1, 1, 256); e->barrier();
    };
    auto encode_dmod_layers = [&](Enc& E, DecCtx& dc, int pos_val, uint64_t b0_val, uint64_t ev_eng0_val, uint64_t ev_eng1_val,
                                  const Buffer& erow_dec, int l_begin, int l_end) {
      for (int l = l_begin; l < l_end; l++) {
        if (dec_engram_split && cfg_.is_engram(l)) {
          const int s = (l == cfg_.engram_layers[0]) ? 0 : 1;
          const uint64_t ev_val = (s == 0) ? ev_eng0_val : ev_eng1_val;
          [ce_of(E) updateFence:f_eng];
          E.between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:eng_ev value:ev_val]; });
          [ce_of(E) waitForFence:f_eng];
          encode_dec_engram_prepare(E, dc, erow_dec, s);
        } else if (dec_engram_overlap && !dec_engram_split && l == cfg_.engram_layers[0]) {
          [ce_of(E) updateFence:f_eng];
          E.between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:eng_ev value:ev_eng0_val]; });
          [ce_of(E) waitForFence:f_eng];
          encode_dec_engram_prepare_both(E, dc, erow_dec);
        }
        encode_dec_attn_side(E, dc, l, pos_val, true, dsync == 2);
        const auto& lay = cache_->layout().layers[l];
        const Buffer tl = P.tbl.sub((size_t)l * tbl_stride, 6 * 3 * 8);
        DecSync ds; ds.rdy = (__bridge void*)rdy; ds.go = (__bridge void*)go;
        ds.go_dn = (dec_two_phase && dsync == 2) ? (__bridge void*)go_dn : nullptr;
        ds.value_base = b0_val; ds.mode = dsync;
        encode_dec_moe_table(E, dc, l, (QType)(int)lay.mat[0].type, (QType)(int)lay.mat[2].type, tl, arena, ds);
      }
      if (l_end == cfg_.n_layers) dec_bg_flush(E, dc, -1);   // engram_bg: no-op with the default plan
    };
    static id<MTLEvent> dchain = [dev newEvent];
    static uint64_t dchain_seq = 0;
    static const bool dec_2cb_on = env_int("MACSEEK_DEC_2CB", 1) != 0;
    const bool do_dec_2cb = !can_use_pre && use_dmod && !dbg_path && dec_2cb_on && cfg_.n_layers > 2;
    uint64_t dc_val = 0;
    if (can_use_pre) {
      e = std::move(P.pre.enc);
      P.pre.pos = -1;
    } else if (use_dmod && !dbg_path) {
      if (do_dec_2cb) {
        encode_dmod_layers(*e, dctx, start, b0, ev_eng, ev_eng1, P.erow.sub(0, 2 * 24 * eng_rb), 0, 2);
        dc_val = ++dchain_seq;
        e->between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeSignalEvent:dchain value:dc_val]; });
      } else {
        encode_dmod_layers(*e, dctx, start, b0, ev_eng, ev_eng1, P.erow.sub(0, 2 * 24 * eng_rb), 0, cfg_.n_layers);
      }
    } else {
  for (int l = 0; l < cfg_.n_layers; l++) {
        LayerW& L = P.L[l];
        if (dec_engram_split && cfg_.is_engram(l)) {
          const int s = (l == cfg_.engram_layers[0]) ? 0 : 1;
          const uint64_t ev_val = (s == 0) ? ev_eng : ev_eng1;
          [ce_of(*e) updateFence:f_eng];
          e->between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:eng_ev value:ev_val]; });
          [ce_of(*e) waitForFence:f_eng];
          const Buffer erow_dec = P.erow.sub(0, 2 * 24 * eng_rb);
          encode_dec_engram_prepare(*e, dctx, erow_dec, s);
        } else if (dec_engram_overlap && !dec_engram_split && l == cfg_.engram_layers[0]) {
          [ce_of(*e) updateFence:f_eng];
          e->between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:eng_ev value:ev_eng]; });
          [ce_of(*e) waitForFence:f_eng];
          const Buffer erow_dec = P.erow.sub(0, 2 * 24 * eng_rb);
          encode_dec_engram_prepare_both(*e, dctx, erow_dec);
        }
        encode_attn_side(*e, l);
        if (dbg_path) dbg_copy(2 * l, P.x);
        const auto& lay = cache_->layout().layers[l];
        q::MoeDecodeArgs m;
        m.t_gate_up = (QType)(int)lay.mat[0].type; m.t_down = (QType)(int)lay.mat[2].type;
        m.n_routed = 6; m.weights = P.rw; m.has_shared = true; m.t_shared = L.sh_gate.t;
        m.shared = q::ExpertSlot{L.sh_gate.b, L.sh_up.b, L.sh_down.b};
        m.x = P.x; m.y = P.sub; m.scratch = P.moe_dec_scratch;
        const Buffer tl = P.tbl.sub((size_t)l * tbl_stride, 6 * 3 * 8);
        if (use_dmod) {
          DecSync ds; ds.rdy = (__bridge void*)rdy; ds.go = (__bridge void*)go; ds.value_base = b0; ds.mode = dsync;
          encode_dec_moe_table(*e, dctx, l, m.t_gate_up, m.t_down, tl, arena, ds);   // ends with a barrier
          if (dbg_path) dbg_copy(2 * l + 1, P.sub);
          continue;
        }
        if (dsync == 0) {
          e->between([&](void* cb) {
            id<MTLCommandBuffer> c = (__bridge id<MTLCommandBuffer>)cb;
            [c encodeSignalEvent:rdy value:b0 + 1 + l];
            [c encodeWaitForEvent:go value:b0 + 1 + l];
          });
          e->use_resources(arena);
          q::encode_moe_decode_table(*e, m, tl);
        } else {
          [ce_of(*e) updateFence:f_att];
          e->between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeSignalEvent:rdy value:b0 + 1 + l]; });
          [ce_of(*e) waitForFence:f_att];
          q::encode_moe_decode_table_part(*e, m, tl, dsync == 1 ? q::MoePart::SharedGu : q::MoePart::Shared);
          [ce_of(*e) updateFence:f_gap];
          e->between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:go value:b0 + 1 + l]; });
          [ce_of(*e) waitForFence:f_gap];
          e->use_resources(arena);
          q::encode_moe_decode_table_part(*e, m, tl, dsync == 1 ? q::MoePart::AfterSharedGu : q::MoePart::Routed);
        }
        e->barrier();
        if (dbg_path) dbg_copy(2 * l + 1, P.sub);   // MoE output of layer l
      }
      if (use_dmod) dec_bg_flush(*e, dctx, -1);   // engram_bg: no-op with the default plan
    }
    if (!do_dec_2cb) encode_head(*e);
    head_done = true;
    std::vector<int32_t> dbg_ids;
    prof_.encode_ms += tenc.ms();
    e->commit();
    // Layer-0 token-ID prefetcher: overlap layer 0 expert reads with embed + layer 0 attention (~0.75 ms).
    if (l0_pred_on && !tforce && !P.mem_pressure.load(std::memory_order_relaxed) && (uint32_t)toks[0] < P.l0_tab.size()) {
      const auto& ent = P.l0_tab[(uint32_t)toks[0]];
      if (ent.tok == toks[0]) {
        int l0_ids[6];
        for (int k = 0; k < 6; k++) l0_ids[k] = ent.ids[k];
        cache_->prefetch(0, l0_ids, 6);
      }
    }
    bool eng0_sig = !dec_engram_split, eng1_sig = !dec_engram_split;
    if (dec_engram_overlap && !dec_engram_split) {
      // Wait for async engram rows while GPU executes embed + layer 0 (~0.7-1 ms vs ~0.32 ms engram fetch).
      Timer tw_e;
      tk0.wait(); tk1.wait();
      eng_ev.signaledValue = ev_eng;
      engram_ms += tw_e.ms();
    } else if (dec_engram_split && cfg_.engram_layers[0] == 0) {
      Timer tw_e;
      tk0.wait();
      eng_ev.signaledValue = ev_eng;
      eng0_sig = true;
      engram_ms += tw_e.ms();
    }
    static const bool lease_release_early = env_int("MACSEEK_LEASE_RELEASE_EARLY", 1) != 0;
    if (!lease_release_early) dec_leases.reserve(cfg_.n_layers);
  for (int l = 0; l < cfg_.n_layers; l++) {
      Timer tw;
      while (rdy.signaledValue < b0 + 1 + l) { }
      wait_ms += tw.ms();
      if (lease_release_early && l > 0) dec_active_lease.release();
      Timer tx;
      int rids_cur[6];
      const int* rsrc = tforce ? tforced : (const int*)P.rids.cpu();
      for (int k = 0; k < 6; k++) rids_cur[k] = rsrc[k];
      ExpertLease lease = cache_->ensure(l, rids_cur, 6);
      static const bool pf_cancel = env_int("MACSEEK_PF_CANCEL", 1) != 0;
      if (dbg_path) for (int k = 0; k < 6; k++) dbg_ids.push_back(rids_cur[k]);
      const bool pf = pred_on && !tforce && !P.mem_pressure.load(std::memory_order_relaxed);
      uint64_t* t = (uint64_t*)((char*)P.tbl.cpu() + (size_t)l * tbl_stride);
      for (int k = 0; k < 6; k++) for (int j = 0; j < 3; j++) t[k * 3 + j] = lease.views[k].gpu[j];
      if (dsync != 0 && !lease.ticket) {
        // all hits: release the GPU first, then cancel stale prefetches + predict/prefetch next layer
        go.signaledValue = b0 + 1 + l;
        if (dec_two_phase && dsync == 2) go_dn.signaledValue = b0 + 1 + l;
        if (pf_cancel) cache_->cancel_unused_prefetches(l);
        if (l == 0 && l0_pred_on && !tforce && (uint32_t)toks[0] < P.l0_tab.size()) {
          auto& ent = P.l0_tab[(uint32_t)toks[0]];
          ent.tok = toks[0];
          for (int k = 0; k < 6; k++) ent.ids[k] = (int16_t)rids_cur[k];
        }
        if (pred_bias_alpha > 0.f) P.pred_adapt.update_bias(l, (const float*)P.asc.router_logits.cpu(), pred_bias_alpha);
        if (pred_track) P.pred_adapt.update(l, rids_cur);
        if (pf) prefetch_predicted(l);
      } else {
        if (pf_cancel) cache_->cancel_unused_prefetches(l);
        auto dec_post = [&]() {
          if (l == 0 && l0_pred_on && !tforce && (uint32_t)toks[0] < P.l0_tab.size()) {
            auto& ent = P.l0_tab[(uint32_t)toks[0]];
            ent.tok = toks[0];
            for (int k = 0; k < 6; k++) ent.ids[k] = (int16_t)rids_cur[k];
          }
          if (pred_bias_alpha > 0.f) P.pred_adapt.update_bias(l, (const float*)P.asc.router_logits.cpu(), pred_bias_alpha);
          if (pred_track) P.pred_adapt.update(l, rids_cur);
          if (pf) prefetch_predicted(l);
        };
        const int pf_l = (l + 1 < cfg_.n_layers) ? (l + 1) : l;
        const bool dec_late_pf = pf_policy_for(pf_l).dec_late_pf;
        if (dec_two_phase && dsync == 2 && lease.ticket) {
          if (!dec_late_pf) dec_post();
          lease.wait_gu();
          go.signaledValue = b0 + 1 + l;
          if (dec_late_pf) dec_post();   // run softmax + prefetch in parallel with GPU RoutedGu!
          lease.wait();
          go_dn.signaledValue = b0 + 1 + l;
        } else {
          dec_post();
          if (lease.ticket) lease.wait();
          go.signaledValue = b0 + 1 + l;
          if (dec_two_phase && dsync == 2) go_dn.signaledValue = b0 + 1 + l;
        }
      }
      if (lease_release_early) dec_active_lease = std::move(lease);
      else dec_leases.push_back(std::move(lease));
      exp_ms += tx.ms();
      if (dec_engram_split) {
        if (!eng0_sig && l == cfg_.engram_layers[0] - 1) {
          Timer tw_e;
          tk0.wait();
          eng_ev.signaledValue = ev_eng;
          eng0_sig = true;
          engram_ms += tw_e.ms();
        }
        if (!eng1_sig && l == cfg_.engram_layers[1] - 1) {
          Timer tw_e;
          tk1.wait();
          eng_ev.signaledValue = ev_eng1;
          eng1_sig = true;
          engram_ms += tw_e.ms();
        }
      }
      if (do_dec_2cb && l == 0) {
        // Encode & commit CB2 (L2..L39 + head) in parallel with GPU executing L0 RoutedDown + engram_kv + L1!
        auto e2 = std::make_unique<Enc>();
        e2->between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:dchain value:dc_val]; });
        encode_dmod_layers(*e2, dctx, start, b0, ev_eng, ev_eng1, P.erow.sub(0, 2 * 24 * eng_rb), 2, cfg_.n_layers);
        encode_head(*e2);
        e2->commit();
        e_cb1 = std::move(e);
        e = std::move(e2);
      }
    }
    if (dec_engram_split) {
      if (!eng0_sig) { Timer tw_e; tk0.wait(); eng_ev.signaledValue = ev_eng; eng0_sig = true; engram_ms += tw_e.ms(); }
      if (!eng1_sig) { Timer tw_e; tk1.wait(); eng_ev.signaledValue = ev_eng1; eng1_sig = true; engram_ms += tw_e.ms(); }
    }
    // Pre-encode next decode token's body (embed + layers 0..39) during the ~2.1 ms GPU tail (layer 39 routed MoE + head).
    // Does not mutate any shared GPU buffer contents; only records Metal commands for pos = start + 1.
    if (pre_encode_on && use_dmod && !dbg_path && start + 1 < P.ast.opt.max_pos) {
      P.pre.clear();
      const uint64_t b0_next = tb;
      tb += cfg_.n_layers;
      const uint64_t ev_eng_next = dec_engram_overlap ? ++eng_seq : 0;
      const uint64_t ev_eng1_next = dec_engram_split ? ++eng_seq : ev_eng_next;
      auto pe = std::make_unique<Enc>();
      arch::encode_embed(*pe, emb_type, P.embrows, (uint32_t)emb_rb, h, 1, 4);
      pe->barrier();
      DecCtx dc_next = dctx;
      dc_next.hcur = 0;
      dc_next.bg[0] = {}; dc_next.bg[1] = {};
      const Buffer erow_next = P.erow_b[0].sub(0, 2 * 24 * eng_rb);
      if (!dec_engram_overlap) encode_dec_prologue(*pe, dc_next, erow_next);
      encode_dmod_layers(*pe, dc_next, start + 1, b0_next, ev_eng_next, ev_eng1_next, erow_next, 0, cfg_.n_layers);
      P.pre.enc = std::move(pe);
      P.pre.pos = start + 1;
      P.pre.b0 = b0_next;
      P.pre.ev_eng = ev_eng_next;
      P.pre.ev_eng1 = ev_eng1_next;
      P.pre.hcur = dc_next.hcur;
      P.pre.engram_overlap = dec_engram_overlap;
      P.pre.engram_split = dec_engram_split;
    }
    if (dbg_path) {
      e->wait();
      FILE* f = fopen(dbg_path, "ab");
      fwrite(dbg_ids.data(), 4, dbg_ids.size(), f);
      fwrite(P.dbg.cpu(), 4, 80 * 5120, f);
      fwrite(P.dbg2.cpu(), 4, 3 * 8 * 32768, f);
      fwrite(P.rw.cpu(), 4, 6, f);   // last layer's routing weights
      fclose(f);
    }
  } else
  if (pipe) {
    // Pipelined decode (docs/integration.md): GPU-ordered chain att(0) moe(0) att(1) ... ; att(l+1) is encoded and
    // committed while att(l) runs; moe(l) is reserved in the queue before att(l+1) and encoded once the router ids are
    // known. Ordering via an MTLEvent (embed signals c0+1, att(l) c0+2+2l, moe(l) c0+3+2l); router readiness via an
    // MTLSharedEvent the CPU spins on.
    id<MTLDevice> dev = (__bridge id<MTLDevice>)Device::get().device();
    static id<MTLEvent> chain = [dev newEvent];
    static id<MTLSharedEvent> rdy = [dev newSharedEvent];
    static uint64_t base = 0, rbase = 0;
    const uint64_t c0 = base, r0 = rbase;
    e->between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeSignalEvent:chain value:c0 + 1]; });
    e->commit();
    std::vector<std::unique_ptr<Enc>> keep;
    keep.push_back(std::move(e));
    auto make_att = [&](int l) {
      auto E = std::make_unique<Enc>(false);
      E->enqueue();
      const uint64_t wv = c0 + 1 + 2 * (uint64_t)l, sv = wv + 1;
      E->between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:chain value:wv]; });
      Timer tenc;
      encode_attn_side(*E, l);
      prof_.encode_ms += tenc.ms();
      E->between([&](void* cb) {
        [(__bridge id<MTLCommandBuffer>)cb encodeSignalEvent:chain value:sv];
        [(__bridge id<MTLCommandBuffer>)cb encodeSignalEvent:rdy value:r0 + 1 + (uint64_t)l];
      });
      E->commit();
      return E;
    };
    std::unique_ptr<Enc> att = make_att(0);
  for (int l = 0; l < cfg_.n_layers; l++) {
      LayerW& L = P.L[l];
      auto moe = std::make_unique<Enc>(false);
      moe->enqueue();
      std::unique_ptr<Enc> next_att;
      if (l + 1 < cfg_.n_layers) next_att = make_att(l + 1);
      else { next_att = std::make_unique<Enc>(false); next_att->enqueue(); }   // reserved head CB
      Timer tw;
      while (rdy.signaledValue < r0 + 1 + (uint64_t)l) { }
      wait_ms += tw.ms();
      Timer tx;
      const int* ids = (const int*)P.rids.cpu();
      ExpertLease lease = cache_->ensure(l, ids, 6);
      if (pred_on) prefetch_predicted(l);
      const uint64_t wv = c0 + 2 + 2 * (uint64_t)l, sv = wv + 1;
      moe->between([&](void* cb) {
        [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:chain value:wv];
        lease.encode_wait(cb);
      });
      encode_moe_decode_layer(*moe, L, lease);
      moe->between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeSignalEvent:chain value:sv]; });
      lease.release_after(moe->cmdbuf());
      moe->commit();
      exp_ms += tx.ms();
      keep.push_back(std::move(att));
      keep.push_back(std::move(moe));
      att = std::move(next_att);
    }
    e = std::move(att);
    const uint64_t wv = c0 + 1 + 2 * (uint64_t)cfg_.n_layers;
    e->between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:chain value:wv]; });
    base = wv; rbase = r0 + cfg_.n_layers;
    for (auto& k : keep) { k->wait(); gpu_ms += k->gpu_ms(); }
  } else
  for (int l = 0; l < cfg_.n_layers; l++) {
    LayerW& L = P.L[l];
    Timer tenc;
    // prefill: start streaming layer 0's first `pf_lead` experts while layer 0 attention runs; later layers are
    // prefetched right after layer l's last MoE group is ensured (below) so l+1 never evicts l's own experts.
    if (!dec && n >= pf_prefetch_min) {
      if (l == 0) cache_->prefetch(0, all_ids.data(), std::min(384, pf_lead), 0, PrefetchMode::Bulk);
      if (!pf_pred && pf_lead_early && l + 1 < cfg_.n_layers) cache_->prefetch(l + 1, all_ids.data(), std::min(384, pf_lead), 0, PrefetchMode::Bulk);
    }
    static const bool dbg_pf = getenv("MACSEEK_DBG_PF") != nullptr;   // diagnostics: prefill per-layer row-0 checkpoints
    auto dbg_pf_copy = [&](int slot, Buffer src) {
      static void* pso_dbg = Device::get().pipeline("dbg_copy");
      const uint32_t cnt = 5120;
      e->barrier();
      e->set_pipeline(pso_dbg); e->set_buffer(0, src); e->set_buffer(1, P.dbg.sub((size_t)slot * 5120 * 4, 5120 * 4));
      e->set_value(2, cnt); e->dispatch_threads(cnt, 1, 1, 256); e->barrier();
    };
    if (dbg_pf && !dec && l > 0) dbg_pf_copy(2 * l - 1, P.sub);   // MoE output of layer l-1 (row 0)
    encode_attn_side(*e, l);
    if (dbg_pf && !dec) dbg_pf_copy(2 * l, P.x);                   // FFN input of layer l (row 0)
    prof_.encode_ms += tenc.ms();
    static const int force_mode = (int)env_int("MACSEEK_PROF_FORCE", 0);
    if (dec && force_mode == 2) {
      // PROFILING ONLY: forced experts are known up front, so the whole token goes in one command buffer (no handoff)
      static const int forced[6] = {0, 1, 2, 3, 4, 5};
      ExpertLease lease = cache_->ensure(l, forced, 6);
      lease.wait();
      encode_moe_decode_layer(*e, L, lease);
      e->barrier();
      lease.release_after(e->cmdbuf());
      continue;
    }
    Timer tw;
    e->wait();
    wait_ms += tw.ms();
    gpu_ms += e->gpu_ms();
    if (prev_moe_tail) { prev_moe_tail->wait(); moe_gpu_ms += prev_moe_tail->gpu_ms(); prev_moe_tail.reset(); }

    // ---- MoE ----
    Timer tx;
    const int* ids = (const int*)P.rids.cpu();
    if (dec) {
      static const bool force_ids = env_int("MACSEEK_PROF_FORCE", 0) != 0;   // PROFILING ONLY: wrong output
      static const int forced[6] = {0, 1, 2, 3, 4, 5};
      ExpertLease lease = cache_->ensure(l, force_ids ? forced : ids, 6);
      if (pred_on && !force_ids) prefetch_predicted(l);
      e = std::make_unique<Enc>();
      if (dec_cpu_wait) lease.wait();
      else e->between([&](void* cb) { lease.encode_wait(cb); });
      encode_moe_decode_layer(*e, L, lease);
      e->barrier();
      lease.release_after(e->cmdbuf());
    } else {
      if (pf_pred && n >= pf_prefetch_min && l + 1 < cfg_.n_layers) {
        const float* lg = (const float*)P.plog_n.cpu();
        const float* bias = (const float*)P.L[l + 1].bias.b.cpu();
        std::vector<char> want(384, 0);
        std::pair<float, int> sc[384];
        const int k = std::min(pf_pred_k, 384);
        for (int t = 0; t < n; t++) {
          const float* r = lg + (size_t)t * 384;
          for (int x = 0; x < 384; x++) { float v = r[x]; float sp = v > 20.f ? v : std::log1p(std::exp(v)); sc[x] = {std::sqrt(sp) + bias[x], x}; }
          std::partial_sort(sc, sc + k, sc + 384, [](auto& a, auto& b) { return a.first > b.first; });
          for (int i = 0; i < k; i++) want[sc[i].second] = 1;
        }
        std::vector<int> ids;
        for (int x = 0; x < 384; x++) if (want[x]) ids.push_back(x);
        cache_->prefetch(l + 1, ids.data(), (int)ids.size(), 0, PrefetchMode::Bulk);
      }
      // CPU routing tables, experts processed in groups that fit the cache
      Timer troute;
      const float* rw = (const float*)P.rw.cpu();
      if (l == 0) {
        const uint8_t* vmask = has_vl ? (const uint8_t*)P.vl_mask.cpu() : nullptr;
        for (int t = 0; t < n; t++) {
          if (vmask && vmask[t]) continue;
          if ((uint32_t)toks[t] >= P.l0_tab.size()) continue;
          auto& ent = P.l0_tab[(uint32_t)toks[t]];
          ent.tok = toks[t];
          for (int k = 0; k < 6; k++) ent.ids[k] = (int16_t)ids[t * 6 + k];
        }
      }
      std::vector<std::vector<int>> toks_of(384);
      int exp_cnts[384] = {};
      for (int t = 0; t < n; t++) for (int k = 0; k < 6; k++) {
        int eid = ids[t * 6 + k];
        toks_of[eid].push_back(t * 6 + k);
        exp_cnts[eid]++;
      }
      static const bool pf_w_lfu = env_int("MACSEEK_PF_WEIGHTED_LFU", 1) != 0;
      if (pf_w_lfu && n >= 64) cache_->record_weights(l, exp_cnts, 384);
      std::vector<int> used;
      for (int x = 0; x < 384; x++) if (!toks_of[x].empty()) used.push_back(x);
      // cached experts first, so the GPU starts while misses load
      // MACSEEK_PF_CACHED_FIRST=1: process cached experts first (GPU starts sooner) - but then the order in which groups
      // accumulate into Y depends on cache timing, so outputs are not bit-reproducible. Default: fixed id order.
      static const bool cached_first = env_int("MACSEEK_PF_CACHED_FIRST", 0) != 0;
      if (cached_first) std::stable_partition(used.begin(), used.end(), [&](int x) { return cache_->contains(l, x); });
      static const int moe_group_small = (int)env_int("MACSEEK_MOE_GROUP_SMALL", 0);
      static const int moe_group_small_max = (int)env_int("MACSEEK_MOE_GROUP_SMALL_MAX", 0);
      const int G = std::max(1, (moe_group_small > 0 && n <= moe_group_small_max) ? moe_group_small : o_.moe_group);
      const int ngroups = ((int)used.size() + G - 1) / G;
      route_ms += troute.ms();
      experts_used += (long)used.size(); groups_run += ngroups;
      std::vector<ExpertLease> leases(ngroups);
      std::vector<std::unique_ptr<Enc>> encs(ngroups);
      auto group_ids = [&](int gi) { return std::vector<int>(used.begin() + gi * G, used.begin() + std::min((int)used.size(), (gi + 1) * G)); };
      static const bool pf_pin_l = env_int("MACSEEK_PF_PIN", 1) != 0;
      static const bool pf_pin_bal_l = env_int("MACSEEK_PF_PIN_BALANCED", 1) != 0;
      static const int pf_pin_pl_l = (int)env_int("MACSEEK_PF_PIN_FREE_PER_LAYER", 30);
      static const int pf_pin_min_l = (int)env_int("MACSEEK_PF_PIN_MIN_CLASS", 320);
      if (ngroups > 0) leases[0] = cache_->ensure(l, group_ids(0));
      for (int gi = 0; gi < ngroups; gi++) {
        if (gi + 1 < ngroups) leases[gi + 1] = cache_->ensure(l, group_ids(gi + 1));  // overlap I/O with this group
        else if (!pf_pred && !pf_lead_early && pf_lead > 0 && n >= pf_prefetch_min && l + 1 < cfg_.n_layers) {
          // Pin layer l's hottest resident experts BEFORE prefetch(l+1) evicts them!
          if (pf_pin_l && pf_pin_bal_l && n >= 1024) pinned_ += cache_->pin_layer_resident(l, pf_pin_pl_l, pf_pin_min_l);
          cache_->prefetch(l + 1, all_ids.data(), std::min(384, pf_lead), 0, PrefetchMode::Bulk);  // overlap l+1 with l's last group + l+1 attn
        }
        if (gi >= 2) { encs[gi - 2]->wait(); moe_gpu_ms += encs[gi - 2]->gpu_ms(); encs[gi - 2].reset(); }  // scratch reuse
        std::vector<int> gids = group_ids(gi);
        const int sb = gi & 1;
        // routing arrays for this group in route_dev[sb]: tok[total], wt[total], slot_of[n*6]
        int total = 0;
        for (int x : gids) total += (int)toks_of[x].size();
        int* tok = (int*)P.route_dev[sb].cpu();
        float* wtp = (float*)(tok + n * 6);
        int* slot_of = (int*)(wtp + n * 6);
        for (int i = 0; i < n * 6; i++) slot_of[i] = -1;
        std::vector<int> offs(gids.size() + 1, 0);
        std::vector<q::ExpertSlot> slots(gids.size());
        int c = 0;
        for (size_t j = 0; j < gids.size(); j++) {
          offs[j] = c;
          for (int ent : toks_of[gids[j]]) { tok[c] = ent / 6; wtp[c] = rw[ent]; slot_of[ent] = c; c++; }
          auto& v = leases[gi].views[j];
          slots[j] = q::ExpertSlot{v.mat[0], v.mat[1], v.mat[2]};
        }
        offs[gids.size()] = c;
        encs[gi] = std::make_unique<Enc>();
        Enc& eg = *encs[gi];
        if (cpu_wait_io) leases[gi].wait();
        // groups accumulate into the same Y (sub): order their command buffers on the GPU (they may otherwise
        // overlap: untracked resources), while the CPU keeps encoding / loading ahead
        eg.between([&](void* cb) {
          id<MTLCommandBuffer> c = (__bridge id<MTLCommandBuffer>)cb;
          if (gi > 0) [c encodeWaitForEvent:pchain value:pval];
          if (!cpu_wait_io) leases[gi].encode_wait(cb);
        });
        {  // grow this scratch if the group needs more (only after the CB that used it finished: waited above)
          size_t need = q::moe_prefill_scratch_bytes(total, n, (int)gids.size());
          if (need > P.moe_scr[sb].size) {
            if (gi >= 1 && encs[gi - 1] && sb == ((gi - 1) & 1)) encs[gi - 1]->wait();
            if (P.moe_scr_owned[sb]) Device::get().release(P.moe_scr[sb]);
            P.moe_scr[sb] = Device::get().alloc(need + (need >> 3), "moe_pf");
            P.moe_scr_owned[sb] = true;
          }
        }
        q::MoePrefillArgs m;
        m.t_gate_up = (QType)(int)leases[gi].views[0].type[0]; m.t_down = (QType)(int)leases[gi].views[0].type[2];
        m.n_tokens = n; m.n_exp = (int)gids.size(); m.slots = slots.data(); m.offs = offs.data();
        m.tok = P.route_dev[sb].sub(0, (size_t)n * 6 * 4); m.wt = P.route_dev[sb].sub((size_t)n * 6 * 4, (size_t)n * 6 * 4);
        m.slot_of = P.route_dev[sb].sub((size_t)n * 6 * 8, (size_t)n * 6 * 4); m.k_per_token = 6;
        m.has_shared = gi == 0; m.t_shared = L.sh_gate.t; m.shared = q::ExpertSlot{L.sh_gate.b, L.sh_up.b, L.sh_down.b};
        const bool direct_ffn_f16 = use_direct_ffn_f16(pf_fuse, dec, n, mvn_max(), dbg_pf, dbg_pf_on);
        m.X = direct_ffn_f16 ? P.x.sub(0, (size_t)n * 5120 * 2) : P.x;
        m.x_f16 = direct_ffn_f16;
        m.Y = P.sub; m.scratch = P.moe_scr[sb];
        m.overwrite = pf_fuse.moe_overwrite && n > mvn_max() && gi == 0;
        q::encode_moe_prefill(eg, m);
        eg.between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeSignalEvent:pchain value:++pval]; });
        leases[gi].release_after(eg.cmdbuf());
        eg.commit();
        (void)total;
      }
      static const bool pf_overlap = env_int("MACSEEK_PF_OVERLAP", 1) != 0;
      const bool do_ov = pf_overlap && !dbg_pf && ngroups > 0;
      const int wait_lim = do_ov ? ngroups - 1 : ngroups;
      for (int gi = 0; gi < wait_lim; gi++) if (encs[gi]) { encs[gi]->wait(); moe_gpu_ms += encs[gi]->gpu_ms(); }
      if (pf_pin_l && pf_pin_bal_l && n >= 1024) {
        pinned_ += cache_->pin_layer_resident(l, pf_pin_pl_l, pf_pin_min_l);
      }
      e = std::make_unique<Enc>();
      if (do_ov) {
        prev_moe_tail = std::move(encs[ngroups - 1]);
        e->between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:pchain value:pval]; });
      }
    }
    exp_ms += tx.ms();
  }

  // ---- head ----

  int32_t next = -1;
  if (!head_done) encode_head(*e);

  Timer tw;
  e->wait();
  wait_ms += tw.ms();
  gpu_ms += e->gpu_ms();
  if (e_cb1) { e_cb1->wait(); gpu_ms += e_cb1->gpu_ms(); e_cb1.reset(); }
  dec_active_lease.release();
  dec_leases.clear();
  if (prev_moe_tail) { prev_moe_tail->wait(); moe_gpu_ms += prev_moe_tail->gpu_ms(); prev_moe_tail.reset(); }
  if (pf_engram_split) { tk0.wait(); tk1.wait(); }
  if (!P.cache_flushed) { Device::get().flush_shader_cache(); P.cache_flushed = true; }
  if (topk_out) {
    const int k = std::clamp(topk_k, 1, arch::kSampleK);
    topk_out->k = k;
    memcpy(topk_out->vals, P.topk_v.cpu(), (size_t)k * 4);
    memcpy(topk_out->ids, P.topk_i.cpu(), (size_t)k * 4);
    topk_out->lse = *(const float*)P.topk_lse.cpu();
    next = (int32_t)topk_out->ids[0];
  } else {
    next = *(const int32_t*)P.amax_i.cpu();
  }
  if (getenv("MACSEEK_DBG_PF") && !dec) {
    FILE* f = fopen(getenv("MACSEEK_DBG_PF"), "ab");
    fwrite(P.dbg.cpu(), 4, 80 * 5120, f);
    fwrite(P.dbg2.cpu(), 4, 3 * 8 * 32768, f);
    fclose(f);
  }
  P.last_logits_offset = logits_all ? (size_t)(n - 1) * V : 0;
  if (logits_all) memcpy(logits_all, P.logits.cpu(), (size_t)n * V * 4);
  if (logits_last) memcpy(logits_last, (const float*)P.logits.cpu() + P.last_logits_offset, (size_t)V * 4);
  pos_ += n;
  const LayerStats st1 = cache_->total_stats();
  if (dec) {
    // 0-cost top1 - second-chunk-max logit margin from arch_argmax's 64-chunk sample_part buffer (~0.15 us).
    if (!topk_out) {
      const float* sp = (const float*)P.asc.sample_part.cpu();
      float m1 = -1e30f, m2 = -1e30f;
      for (int g = 0; g < 64; g++) {
        float v = sp[2 * g];
        if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) { m2 = v; }
      }
      last_margin_ = (m1 > -1e29f && m2 > -1e29f) ? (m1 - m2) : 0.f;
    }
    if ((++P.dec_steps & 63) == 0) {
      MemStatus cur = mem_status();
      // Detect real swap or VM compressor growth (not unfaulted Metal scratch in phys_footprint).
      P.mem_pressure.store(swap_grew(P.mem_base, cur, 128ull << 20) ||
                           (cur.compressed > P.mem_base.compressed + (1024ull << 20)),
                           std::memory_order_relaxed);
    }
    if (lfu_cost_alpha > 0.f && (P.dec_steps & 7) == 0) {
      cache_->set_layer_weight(0, 1.0 + lfu_cost_alpha);
      for (int l = 1; l < cfg_.n_layers; l++) {
        double mean_acc = 0.0;
        for (int r = 0; r < 6; r++) mean_acc += P.pred_adapt.rank_acc[l][r];
        mean_acc /= 6.0;
        cache_->set_layer_weight(l, 1.0 + lfu_cost_alpha * (1.0 - mean_acc));
      }
    }
    prof_.tokens++; prof_.total_ms += tt.ms(); prof_.gpu_wait_ms += wait_ms; prof_.expert_ms += exp_ms; prof_.engram_ms += engram_ms;
    prof_.gpu_ms += gpu_ms; prof_.io_stall_ms += st1.stall_ms - st0.stall_ms; prof_.io_bytes += st1.bytes_read - st0.bytes_read;
  } else {
    pprof_.chunks++; pprof_.tokens += n; pprof_.total_ms += tt.ms(); pprof_.engram_ms += engram_ms;
    pprof_.main_gpu_ms += gpu_ms; pprof_.main_wait_ms += wait_ms; pprof_.moe_ms += exp_ms; pprof_.moe_gpu_ms += moe_gpu_ms;
    pprof_.route_ms += route_ms; pprof_.io_bytes += st1.bytes_read - st0.bytes_read;
    pprof_.experts_used += experts_used; pprof_.groups += groups_run;
    if (env_int("MACSEEK_PROF", 0))
      fprintf(stderr, "prefill-prof: pos %d n %d total %.0f ms | engram %.0f | main gpu %.0f wait %.0f | moe %.0f (gpu %.0f) route %.1f | "
              "io %.2f GB | experts %ld groups %ld\n", start, n, tt.ms(), engram_ms, gpu_ms, wait_ms, exp_ms, moe_gpu_ms, route_ms,
              (st1.bytes_read - st0.bytes_read) / 1e9, experts_used, groups_run);
  }
  return next;
}

// ---------------------------------------------------------------- bit-exact speculative verify ----
static inline float argmax_chunk_margin(const float* sample_part, int row) {
  const float* sp = sample_part + (size_t)row * 128;
  float m1 = -1e30f, m2 = -1e30f;
  for (int g = 0; g < 64; g++) {
    float v = sp[2 * g];
    if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) { m2 = v; }
  }
  return (m1 > -1e29f && m2 > -1e29f) ? (m1 - m2) : 0.f;
}

void Model::warmup_verify(int max_k) {
  auto& P = *p_;
  auto& V = P.vbuf;
  auto& d = Device::get();
  V.ensure_init(cfg_, P.ast);
  // Pre-compile Metal pipelines for verify_step up to max_k (0 GPU work, 0 state mutation).
  // Derives routed expert quantization types from ExpertLayout and resolves pipelines across worker threads.
  const auto pipelines = warmup_verify_pipelines(cache_->layout(), max_k);
  const bool parallel_warmup = env_int("MACSEEK_PARALLEL_WARMUP", 1) != 0;
  parallel_for_bounded(pipelines.size(), parallel_warmup, 0, [&](size_t idx) {
    @autoreleasepool {
      d.pipeline(pipelines[idx]);
    }
  });
}

int Model::verify_step(const int32_t* toks, int n, int32_t* out_toks, float* out_margins, const float* draft_reach) {
  if (n <= 1) {
    out_toks[0] = decode(toks[0]);
    if (out_margins) out_margins[0] = last_margin_;
    return 1;
  }
  if (n > 8) n = 8;
  auto& P = *p_;
  auto& V = P.vbuf;
  P.pre.clear();
  if (pinned_ > 0) { cache_->unpin_resident(); pinned_ = 0; }
  if (pos_ + n > P.ast.opt.max_pos) {
    fprintf(stderr, "macseek: verify_step pos %d + n %d > max_pos %d\n", pos_, n, P.ast.opt.max_pos);
    abort();
  }
  V.ensure_init(cfg_, P.ast);

  Timer tt;
  const int start = pos_;
  const LayerStats st0 = cache_->total_stats();

  // 1) Snapshot rollback state (EngramHasher + 4 compressor partial states <= 32 KiB total)
  const EngramHasher::State hs_bak = hasher_->state();
  for (int i = 0; i < 4; i++) memcpy(V.cst_bak[i].data(), P.ast.cst[i].cpu(), P.ast.cst[i].size);

  // 2) CPU: Engram hashes + async row fetches + token embeddings
  Timer te;
  const size_t emb_rb = te_->row_bytes();
  const size_t eng_rb = ef_->row_bytes();
  const int emb_type = (int)te_->type();
  const int eng_type = (int)ef_->type();
  if (P.epend.active) { P.epend.t0.wait(); P.epend.t1.wait(); P.epend.active = false; }
  std::vector<uint32_t> ehs((size_t)n * 48);
  hasher_->hash_from(hs_bak, toks, n, ehs.data());
  std::vector<uint64_t> er0((size_t)n * 24), er1((size_t)n * 24);
  for (int t = 0; t < n; t++)
    for (int c = 0; c < 24; c++) { er0[t * 24 + c] = ehs[t * 48 + c]; er1[t * 24 + c] = ehs[t * 48 + 24 + c]; }
  char* erow_dst = (char*)P.erow_b[0].cpu();
  EngramFetcher::Ticket tk0 = ef_->fetch(er0.data(), er0.size(), erow_dst);
  EngramFetcher::Ticket tk1 = ef_->fetch(er1.data(), er1.size(), erow_dst + (size_t)n * 24 * eng_rb);
  te_->fetch(toks, n, P.embrows.cpu());
  double engram_ms = te.ms();

  // 3) Single Metal command buffer for all 40 layers + head (exact F32 decode math)
  id<MTLDevice> dev = (__bridge id<MTLDevice>)Device::get().device();
  static id<MTLSharedEvent> vrdy = [dev newSharedEvent];
  static id<MTLSharedEvent> vgo = [dev newSharedEvent];
  static id<MTLSharedEvent> vgo_dn = [dev newSharedEvent];
  static id<MTLSharedEvent> veng = [dev newSharedEvent];
  static id<MTLFence> vf_att = [dev newFence];
  static id<MTLFence> vf_gap = [dev newFence];
  static id<MTLFence> vf_gu = [dev newFence];
  static id<MTLFence> vf_eng = [dev newFence];
  static const bool engram_split_sync = env_int("MACSEEK_ENGRAM_SPLIT_SYNC", 0) != 0;
  static const bool verify_comb = env_int("MACSEEK_DEC_COMBINE", 1) != 0;
  static uint64_t vtb = 0, veb = 0;
  const uint64_t b0 = vtb;
  const uint64_t ev_eng0 = ++veb;
  const uint64_t ev_eng1 = engram_split_sync ? ++veb : ev_eng0;
  vtb += cfg_.n_layers;
  static const std::vector<Buffer> no_arena;
  const std::vector<Buffer>& arena = cache_->arena_resident() ? no_arena : cache_->buffers();
  static const bool use_bf16_router = env_bool("MACSEEK_ROUTER_BF16", true);
  static const bool pred_on = env_int("MACSEEK_PRED", 1) != 0;
  static const PrefetchEnvConfig v_pf_env = PrefetchEnvConfig::from_env();
  static const float pred_bias_alpha = (float)env_f("MACSEEK_PRED_BIAS_ALPHA", 0.15);
  static const bool pf_cancel = env_int("MACSEEK_PF_CANCEL", 1) != 0;
  static const bool l0_pred_on = env_int("MACSEEK_L0_PRED", 1) != 0;
  static const bool verify_pred_d2 = env_int("MACSEEK_VERIFY_PRED_D2", 1) != 0;
  static const int verify_pred_k2 = (int)env_int("MACSEEK_VERIFY_PRED_K2", 4);
  static const bool two_phase = env_int("MACSEEK_VERIFY_TWOPHASE", 1) != 0;
  static const bool vprof = env_int("MACSEEK_VERIFY_PROF", 0) != 0;

  auto commit_verify_state = [&](int keep) {
    for (int l = 0; l < cfg_.n_layers; l++) {
      const char* src = (const char*)V.kv_stage.cpu() + (size_t)l * 8 * 512 * 2;
      char* dst = (char*)P.ast.win[l].cpu();
      for (int t = 0; t < keep; t++) {
        const size_t slot = (size_t)((start + t) % attn::kWin);
        memcpy(dst + slot * 512 * 2, src + (size_t)t * 512 * 2, 512 * 2);
      }
    }
    if (keep < n) {
      static const int kv_srcs[4] = {2, 8, 14, 20};
      for (int sl = 0; sl < 4; sl++) {
        const int r = attn::ratio_of(kv_srcs[sl]);
        if (r <= 1) continue;
        float* cst = (float*)P.ast.cst[sl].cpu();
        memcpy(cst, V.cst_bak[sl].data(), V.cst_bak[sl].size());
        const int end_p = start + keep;
        const int first = std::max(start, (end_p / r) * r);
        const float* ck = (const float*)V.ckv[sl].cpu();
        const float* cg = (const float*)V.cgate[sl].cpu();
        for (int p = first; p < end_p; p++) {
          const int off = p - start;
          const int slot = p % r;
          memcpy(cst + (size_t)slot * 512, ck + (size_t)off * 512, 512 * sizeof(float));
          memcpy(cst + (size_t)(r + slot) * 512, cg + (size_t)off * 512, 512 * sizeof(float));
        }
      }
    }
    hasher_->set_state(hs_bak);
    std::vector<uint32_t> tmp((size_t)keep * 48);
    hasher_->hash(toks, keep, tmp.data());
    pos_ = start + keep;
  };

  if (vprof) {
    // Hardware GPU stage profiler (exact per-stage MTLCommandBuffer gpu_ms, only active when MACSEEK_VERIFY_PROF=1).
    tk0.wait(); tk1.wait();
    double st_ms[14] = {};
    auto run_s = [&](int idx, auto&& fn) {
      Enc es;
      fn(es);
      es.wait();
      st_ms[idx] += es.gpu_ms();
    };
    run_s(0, [&](Enc& es) {
      arch::encode_embed(es, emb_type, P.embrows, (uint32_t)emb_rb, V.h, n, 4);
      es.barrier();
      for (int s = 0; s < 2; s++) {
        const int el = cfg_.engram_layers[s];
        arch::encode_engram_rows(es, eng_type, P.erow_b[0].sub((size_t)s * n * 24 * eng_rb, (size_t)n * 24 * eng_rb),
                                 (uint32_t)eng_rb, V.edeq, n * 24);
        es.barrier();
        const W& ew = P.L[el].engram_kv;
        q::encode_matvec_exact_n(es, ew.t, ew.b, ew.rows, ew.cols, V.edeq, V.ekv[s], n);
        es.barrier();
      }
    });
    int hc = 0;
    auto ch = [&]() -> const Buffer& { return hc ? V.h2 : V.h; };
    auto nh = [&]() -> const Buffer& { return hc ? V.h : V.h2; };
    std::vector<ExpertLease> leases;
    leases.reserve(cfg_.n_layers);
    for (int l = 0; l < cfg_.n_layers; l++) {
      const LayerW& L = P.L[l];
      const bool kvsrc = attn::is_kv_source(l), idxsrc = attn::is_index_source(l);
      const int sl = kvsrc ? attn::src_slot(l) : 0;
      const Buffer kv_l = V.kv_stage.sub((size_t)l * 8 * 512 * 2, (size_t)n * 512 * 2);
      run_s(1, [&](Enc& es) {
        if (cfg_.is_engram(l)) {
          arch::HcStep h1; h1.h_in = ch(); h1.h_out = nh(); hc ^= 1; h1.x_sub = V.sub; h1.mix_prev = V.mixF;
          h1.n = n; h1.exact_verify = true; arch::encode_hc_step(es, h1, P.asc); es.barrier();
          const int se = (l == cfg_.engram_layers[0]) ? 0 : 1;
          arch::encode_engram_gate(es, ch(), V.ekv[se], L.engram_gate.b, n, P.asc); es.barrier();
          arch::HcStep h2; h2.h_in = ch(); h2.h_out = ch(); h2.mix_prev = V.mixF;
          h2.fn = L.hc_attn_fn.b; h2.scale = L.hc_attn_scale.b; h2.base = L.hc_attn_base.b;
          h2.mix_out = V.mixA; h2.norm_w = L.attn_norm.b; h2.x_out = V.x;
          h2.n = n; h2.row_splits = 2; h2.exact_verify = true; arch::encode_hc_step(es, h2, P.asc); es.barrier();
        } else {
          arch::HcStep a;
          if (l > 0) { a.h_in = ch(); a.h_out = nh(); a.x_sub = V.sub; hc ^= 1; }
          else { a.h_in = ch(); a.h_out = ch(); a.broadcast_mix_prev = true; }
          a.mix_prev = (l == 0) ? P.mix_ident : V.mixF;
          a.fn = L.hc_attn_fn.b; a.scale = L.hc_attn_scale.b; a.base = L.hc_attn_base.b;
          a.mix_out = V.mixA; a.norm_w = L.attn_norm.b; a.x_out = V.x;
          a.n = n; a.row_splits = 2; a.exact_verify = true; arch::encode_hc_step(es, a, P.asc); es.barrier();
        }
      });
      run_s(2, [&](Enc& es) {
        q::encode_matvec_exact_n(es, L.q_a.t, L.q_a.b, L.q_a.rows, L.q_a.cols, V.x, V.qa, n);
        q::encode_matvec_exact_n(es, L.kv.t, L.kv.b, L.kv.rows, L.kv.cols, V.x, V.kv, n);
        if (kvsrc) { q::encode_matvec_exact_n(es, L.c_kv.t, L.c_kv.b, L.c_kv.rows, L.c_kv.cols, V.x, V.ckv[sl], n);
                     if (L.c_gate) q::encode_matvec_exact_n(es, L.c_gate.t, L.c_gate.b, L.c_gate.rows, L.c_gate.cols, V.x, V.cgate[sl], n); }
        if (idxsrc) q::encode_matvec_exact_n(es, L.idx_proj.t, L.idx_proj.b, L.idx_proj.rows, L.idx_proj.cols, V.x, V.iw, n);
        es.barrier();
      });
      run_s(3, [&](Enc& es) {
        arch::encode_rmsnorm(es, V.qa, L.q_a_norm.b, V.qrn, n, 1280, cfg_.norm_eps);
        attn::encode_kv_window_to(es, P.ast, l, V.kv, L.kv_norm.b, kv_l, start, n);
        if (kvsrc) {
          attn::LayerIO io; io.layer = l; io.c_kv = V.ckv[sl]; io.c_gate = L.c_gate ? V.cgate[sl] : Buffer{};
          io.c_norm = L.c_norm.b; io.idx_wk = L.idx_k.b; io.idx_knorm = L.idx_knorm.b;
          attn::encode_compress(es, P.ast, l, io, start, n, false);
        }
        es.barrier();
      });
      run_s(4, [&](Enc& es) {
        q::encode_matvec_exact_n(es, L.q_b.t, L.q_b.b, L.q_b.rows, L.q_b.cols, V.qrn, V.q, n);
        if (idxsrc) q::encode_matvec_exact_n(es, L.idx_qb.t, L.idx_qb.b, L.idx_qb.rows, L.idx_qb.cols, V.qrn, V.iq, n);
        es.barrier();
      });
      if (idxsrc) run_s(5, [&](Enc& es) { attn::encode_index_verify(es, P.ast, l, V.iq, V.iw, start, n); });
      run_s(6, [&](Enc& es) { attn::encode_sparse_verify(es, P.ast, l, V.q, kv_l, L.sinks.b, V.aout, start, n, verify_comb); });
      run_s(7, [&](Enc& es) {
        if (o_.actq_out) { attn::encode_quant_sim(es, V.aout, (uint32_t)n * 64 * 512, 0); es.barrier(); }
        q::encode_matvec_exact_n(es, L.o_a.t, L.o_a.b, L.o_a.rows, L.o_a.cols, V.aout, V.oa, n, false, 8);
        es.barrier();
        q::encode_matvec_exact_n(es, L.o_b.t, L.o_b.b, L.o_b.rows, L.o_b.cols, V.oa, V.sub, n);
        es.barrier();
      });
      run_s(8, [&](Enc& es) {
        arch::HcStep a; a.h_in = ch(); a.h_out = nh(); hc ^= 1;
        a.x_sub = V.sub; a.mix_prev = V.mixA;
        a.fn = L.hc_ffn_fn.b; a.scale = L.hc_ffn_scale.b; a.base = L.hc_ffn_base.b;
        a.mix_out = V.mixF; a.norm_w = L.ffn_norm.b; a.x_out = V.x;
        a.n = n; a.row_splits = 2; a.exact_verify = true; arch::encode_hc_step(es, a, P.asc); es.barrier();
      });
      run_s(9, [&](Enc& es) {
        const bool bf16 = use_bf16_router && (bool)L.gate_inp_bf16;
        arch::encode_router_fused_n(es, V.x, bf16 ? L.gate_inp_bf16 : L.gate_inp.b, L.bias.b, V.rids, V.rw, n, P.asc, bf16);
        if (pred_on && l + 1 < cfg_.n_layers && !P.pred_w.empty()) {
          const W& pg = P.pred_w[l + 1];
          q::encode_matvec_exact_n(es, pg.t, pg.b, pg.rows, pg.cols, V.x, V.plog, n);
        }
        es.barrier();
      });
      const int* rids = (const int*)V.rids.cpu();
      int uniq_ids[48], n_uniq = 0, tk_to_u[48];
      for (int i = 0; i < n * 6; i++) {
        int id = rids[i], u = -1;
        for (int j = 0; j < n_uniq; j++) if (uniq_ids[j] == id) { u = j; break; }
        if (u < 0) { u = n_uniq; uniq_ids[n_uniq++] = id; }
        tk_to_u[i] = u;
      }
      ExpertLease lease = cache_->ensure(l, uniq_ids, n_uniq);
      if (lease.ticket) lease.wait();
      uint64_t* ptbl = (uint64_t*)((char*)V.ptr_tbl.cpu() + (size_t)l * 4096);
      q::UniqueGuDesc* utbl = (q::UniqueGuDesc*)((char*)V.uniq_tbl.cpu() + (size_t)l * 8192);
      for (int u = 0; u < n_uniq; u++) { utbl[u].g = lease.views[u].gpu[0]; utbl[u].u = lease.views[u].gpu[1]; utbl[u].n_uses = 0; utbl[u].pad = 0; }
      for (int u = n_uniq; u < n * 6; u++) utbl[u].n_uses = 0;
      for (int t = 0; t < n; t++) for (int k = 0; k < 6; k++) {
        int i = t * 6 + k, u = tk_to_u[i];
        ptbl[i * 3 + 0] = lease.views[u].gpu[0]; ptbl[i * 3 + 1] = lease.views[u].gpu[1]; ptbl[i * 3 + 2] = lease.views[u].gpu[2];
        utbl[u].tk[utbl[u].n_uses++] = (uint32_t)((t << 4) | k);
      }
      const auto& lay = cache_->layout().layers[l];
      q::MoeDecodeArgs m;
      m.t_gate_up = (QType)(int)lay.mat[0].type; m.t_down = (QType)(int)lay.mat[2].type;
      m.n_routed = 6; m.weights = V.rw; m.has_shared = true; m.t_shared = L.sh_gate.t;
      m.shared = q::ExpertSlot{L.sh_gate.b, L.sh_up.b, L.sh_down.b};
      m.x = V.x; m.y = V.sub; m.scratch = V.moe_scratch; m.overwrite_shared = true;
      run_s(10, [&](Enc& es) { q::encode_moe_verify_shared(es, m, n, true, true); es.barrier(); });
      const Buffer uniq_l = V.uniq_tbl.sub((size_t)l * 8192, (size_t)n * 6 * sizeof(q::UniqueGuDesc));
      const Buffer ptr_l = V.ptr_tbl.sub((size_t)l * 4096, (size_t)n * 6 * 3 * 8);
      run_s(11, [&](Enc& es) {
        if (!arena.empty()) es.use_resources(arena);
        q::encode_moe_verify_routed(es, m, uniq_l, ptr_l, n);
        es.barrier();
      });
      leases.push_back(std::move(lease));
    }
    run_s(12, [&](Enc& es) {
      arch::HcStep a; a.h_in = ch(); a.h_out = ch(); a.x_sub = V.sub; a.mix_prev = V.mixF;
      a.norm_w = P.out_norm.b; a.x_out = V.x; a.n = n; a.exact_verify = true;
      arch::encode_hc_step(es, a, P.asc); es.barrier();
      q::encode_matvec_exact_n(es, P.head.t, P.head.b, P.head.rows, P.head.cols, V.x, V.logits, n); es.barrier();
      arch::encode_argmax(es, V.logits, n, cfg_.vocab, V.arg, V.arg_val, P.asc); es.barrier();
    });
    static const char* names[13] = {"emb+eng","hc_att","proj","kv+cmp","q_b","index","sparse","oa+ob","hc_ffn","rtr+pd","sh_moe","rt_moe","head"};
    double sum = 0; for (int i = 0; i < 13; i++) sum += st_ms[i];
    static int vprof_cnt = 0;
    if (++vprof_cnt >= 3 && vprof_cnt <= 8) {
      fprintf(stderr, "VPROF K=%d step %d sum=%.2f ms |", n, vprof_cnt, sum);
      for (int i = 0; i < 13; i++) fprintf(stderr, " %s=%.2f", names[i], st_ms[i]);
      fprintf(stderr, "\n");
    }
    const uint32_t* argp = (const uint32_t*)V.arg.cpu();
    for (int t = 0; t < n; t++) out_toks[t] = (int32_t)argp[t];
    int keep = 1;
    while (keep < n && out_toks[keep - 1] == toks[keep]) keep++;
    commit_verify_state(keep);
    return keep;
  }

  static id<MTLEvent> vchain = [(__bridge id<MTLDevice>)Device::get().device() newEvent];
  static uint64_t vchain_seq = 0;
  static const bool use_2cb = env_int("MACSEEK_VERIFY_2CB", 1) != 0;
  const bool do_2cb = use_2cb && cfg_.n_layers > 2;

  Timer tenc;
  Enc e0;
  std::unique_ptr<Enc> e1;
  arch::encode_embed(e0, emb_type, P.embrows, (uint32_t)emb_rb, V.h, n, 4);
  e0.barrier();

  int hcur = 0;
  auto cur_h = [&]() -> const Buffer& { return hcur ? V.h2 : V.h; };
  auto next_h = [&]() -> const Buffer& { return hcur ? V.h : V.h2; };

  auto encode_layer = [&](Enc& e, int l) {
    auto ce = [&]() { return (__bridge id<MTLComputeCommandEncoder>)e.encoder(); };
    auto mv_n = [&](const W& w, const Buffer& x, const Buffer& y, int groups = 1) {
      q::encode_matvec_exact_n(e, w.t, w.b, w.rows, w.cols, x, y, n, false, groups);
    };
    const LayerW& L = P.L[l];
    const bool kvsrc = attn::is_kv_source(l), idxsrc = attn::is_index_source(l);
    const int sl = kvsrc ? attn::src_slot(l) : 0;
    const Buffer kv_l = V.kv_stage.sub((size_t)l * 8 * 512 * 2, (size_t)n * 512 * 2);

    if (engram_split_sync) {
      if (cfg_.is_engram(l)) {
        const int s = (l == cfg_.engram_layers[0]) ? 0 : 1;
        const uint64_t ev = (s == 0) ? ev_eng0 : ev_eng1;
        [ce() updateFence:vf_eng];
        e.between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:veng value:ev]; });
        [ce() waitForFence:vf_eng];
        arch::encode_engram_rows(e, eng_type, P.erow_b[0].sub((size_t)s * n * 24 * eng_rb, (size_t)n * 24 * eng_rb),
                                 (uint32_t)eng_rb, V.edeq, n * 24);
        e.barrier();
        const W& ew = P.L[l].engram_kv;
        q::encode_matvec_exact_n(e, ew.t, ew.b, ew.rows, ew.cols, V.edeq, V.ekv[s], n);
        e.barrier();
      }
    } else if (l == cfg_.engram_layers[0]) {
      [ce() updateFence:vf_eng];
      e.between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:veng value:ev_eng0]; });
      [ce() waitForFence:vf_eng];
      for (int s = 0; s < 2; s++) {
        const int el = cfg_.engram_layers[s];
        arch::encode_engram_rows(e, eng_type, P.erow_b[0].sub((size_t)s * n * 24 * eng_rb, (size_t)n * 24 * eng_rb),
                                 (uint32_t)eng_rb, V.edeq, n * 24);
        e.barrier();
        const W& ew = P.L[el].engram_kv;
        q::encode_matvec_exact_n(e, ew.t, ew.b, ew.rows, ew.cols, V.edeq, V.ekv[s], n);
        e.barrier();
      }
    }

    // ---- HC boundary into attention (+ engram at layers 1 & 14) ----
    if (true) {
    if (cfg_.is_engram(l)) {
      arch::HcStep h1; h1.h_in = cur_h(); h1.h_out = next_h(); hcur ^= 1; h1.x_sub = V.sub; h1.mix_prev = V.mixF;
      h1.n = n; h1.exact_verify = true;
      arch::encode_hc_step(e, h1, P.asc); e.barrier();
      const int se = (l == cfg_.engram_layers[0]) ? 0 : 1;
      arch::encode_engram_gate(e, cur_h(), V.ekv[se], L.engram_gate.b, n, P.asc); e.barrier();
      arch::HcStep h2; h2.h_in = cur_h(); h2.h_out = cur_h(); h2.mix_prev = V.mixF;
      h2.fn = L.hc_attn_fn.b; h2.scale = L.hc_attn_scale.b; h2.base = L.hc_attn_base.b;
      h2.mix_out = V.mixA; h2.norm_w = L.attn_norm.b; h2.x_out = V.x;
      h2.n = n; h2.row_splits = 2; h2.exact_verify = true;
      arch::encode_hc_step(e, h2, P.asc); e.barrier();
    } else {
      arch::HcStep a;
      if (l > 0) { a.h_in = cur_h(); a.h_out = next_h(); a.x_sub = V.sub; hcur ^= 1; }
      else { a.h_in = cur_h(); a.h_out = cur_h(); a.broadcast_mix_prev = true; }
      a.mix_prev = (l == 0) ? P.mix_ident : V.mixF;
      a.fn = L.hc_attn_fn.b; a.scale = L.hc_attn_scale.b; a.base = L.hc_attn_base.b;
      a.mix_out = V.mixA; a.norm_w = L.attn_norm.b; a.x_out = V.x;
      a.n = n; a.row_splits = 2; a.exact_verify = true;
      arch::encode_hc_step(e, a, P.asc); e.barrier();
    }
    }

    // ---- attention projections ----
    if (true) {
      mv_n(L.q_a, V.x, V.qa);
      mv_n(L.kv, V.x, V.kv);
      if (kvsrc) { mv_n(L.c_kv, V.x, V.ckv[sl]); if (L.c_gate) mv_n(L.c_gate, V.x, V.cgate[sl]); }
      if (idxsrc) mv_n(L.idx_proj, V.x, V.iw);
      e.barrier();
    }

    // ---- q_a norm + KV stage + compressor ----
    if (true) {
      arch::encode_rmsnorm(e, V.qa, L.q_a_norm.b, V.qrn, n, 1280, cfg_.norm_eps);
      attn::encode_kv_window_to(e, P.ast, l, V.kv, L.kv_norm.b, kv_l, start, n);
      if (kvsrc) {
        attn::LayerIO io; io.layer = l;
        io.c_kv = V.ckv[sl]; io.c_gate = L.c_gate ? V.cgate[sl] : Buffer{};
        io.c_norm = L.c_norm.b; io.idx_wk = L.idx_k.b; io.idx_knorm = L.idx_knorm.b;
        attn::encode_compress(e, P.ast, l, io, start, n, false);
      }
      e.barrier();
    }

    // ---- q_b + idx_qb ----
    if (true) {
      mv_n(L.q_b, V.qrn, V.q);
      if (idxsrc) mv_n(L.idx_qb, V.qrn, V.iq);
      e.barrier();
    }

    // ---- indexer + sparse attention (exact decode math per token) ----
    if (true) {
      if (idxsrc) attn::encode_index_verify(e, P.ast, l, V.iq, V.iw, start, n);
      attn::encode_sparse_verify(e, P.ast, l, V.q, kv_l, L.sinks.b, V.aout, start, n, verify_comb);
    }

    // ---- output projections ----
    if (true) {
      if (o_.actq_out) { attn::encode_quant_sim(e, V.aout, (uint32_t)n * 64 * 512, 0); e.barrier(); }
      mv_n(L.o_a, V.aout, V.oa, 8);
      e.barrier();
      mv_n(L.o_b, V.oa, V.sub);
      e.barrier();
    }

    // ---- HC boundary into FFN ----
    if (true) {
      arch::HcStep a; a.h_in = cur_h(); a.h_out = next_h(); hcur ^= 1;
      a.x_sub = V.sub; a.mix_prev = V.mixA;
      a.fn = L.hc_ffn_fn.b; a.scale = L.hc_ffn_scale.b; a.base = L.hc_ffn_base.b;
      a.mix_out = V.mixF; a.norm_w = L.ffn_norm.b; a.x_out = V.x;
      a.n = n; a.row_splits = 2; a.exact_verify = true;
      arch::encode_hc_step(e, a, P.asc); e.barrier();
    }

    // ---- router + next-layer prediction ----
    if (true) {
      const bool bf16 = use_bf16_router && (bool)L.gate_inp_bf16;
      arch::encode_router_fused_n(e, V.x, bf16 ? L.gate_inp_bf16 : L.gate_inp.b, L.bias.b, V.rids, V.rw, n, P.asc, bf16);
      if (pred_on && l + 1 < cfg_.n_layers && !P.pred_w.empty()) {
        const W& pg = P.pred_w[l + 1];
        // Prefetch-only Q8_0 router (never affects output): q_mvn (ks=1) beats ks=16 virtual-ks by ~0.5 ms/step.
        q::encode_matvec_n(e, pg.t, pg.b, pg.rows, pg.cols, V.x, V.plog, n);
        if (verify_pred_d2 && l + 2 < cfg_.n_layers) {
          const W& pg2 = P.pred_w[l + 2];
          q::encode_matvec_n(e, pg2.t, pg2.b, pg2.rows, pg2.cols, V.x, V.plog2, n);
        }
      }
    }

    // ---- handshake: shared MoE (overwrite V.sub) runs in gap; routed MoE after go ----
    const auto& lay = cache_->layout().layers[l];
    q::MoeDecodeArgs m;
    m.t_gate_up = (QType)(int)lay.mat[0].type; m.t_down = (QType)(int)lay.mat[2].type;
    m.n_routed = 6; m.weights = V.rw; m.has_shared = true; m.t_shared = L.sh_gate.t;
    m.shared = q::ExpertSlot{L.sh_gate.b, L.sh_up.b, L.sh_down.b};
    m.x = V.x; m.y = V.sub; m.scratch = V.moe_scratch;
    m.overwrite_shared = true;

    const uint64_t val = b0 + 1 + (uint64_t)l;
    [ce() updateFence:vf_att];
    e.between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeSignalEvent:vrdy value:val]; });
    [ce() waitForFence:vf_att];
    q::encode_moe_verify_shared(e, m, n, true, true);
    [ce() updateFence:vf_gap];
    e.between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:vgo value:val]; });
    [ce() waitForFence:vf_gap];
    if (!arena.empty()) e.use_resources(arena);
    const Buffer uniq_l = V.uniq_tbl.sub((size_t)l * 8192, 8192);
    const Buffer ptr_l = V.ptr_tbl.sub((size_t)l * 4096, (size_t)n * 6 * 3 * 8);
    const Buffer ind_l = V.ind_tbl.sub((size_t)l * 64, 64);
    if (two_phase) {
      q::encode_moe_verify_routed(e, m, uniq_l, ptr_l, n, 1, ind_l);  // gate+up+SwiGLU while SSD finishes down!
      [ce() updateFence:vf_gu];
      e.between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:vgo_dn value:val]; });
      [ce() waitForFence:vf_gu];
      if (!arena.empty()) e.use_resources(arena);
      q::encode_moe_verify_routed(e, m, uniq_l, ptr_l, n, 2, ind_l);  // routed down
    } else {
      q::encode_moe_verify_routed(e, m, uniq_l, ptr_l, n, 0, ind_l);
    }
    e.barrier();
  };

  auto encode_head = [&](Enc& e) {
    arch::HcStep a; a.h_in = cur_h(); a.h_out = cur_h(); a.x_sub = V.sub; a.mix_prev = V.mixF;
    a.norm_w = P.out_norm.b; a.x_out = V.x; a.n = n; a.exact_verify = true;
    arch::encode_hc_step(e, a, P.asc); e.barrier();
    q::encode_matvec_exact_n(e, P.head.t, P.head.b, P.head.rows, P.head.cols, V.x, V.logits, n);
    e.barrier();
    arch::encode_argmax(e, V.logits, n, cfg_.vocab, V.arg, V.arg_val, P.asc);
    e.barrier();
  };

  uint64_t vc = 0;
  if (do_2cb) {
    encode_layer(e0, 0);
    encode_layer(e0, 1);
    vc = ++vchain_seq;
    e0.between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeSignalEvent:vchain value:vc]; });
  } else {
    for (int l = 0; l < cfg_.n_layers; l++) encode_layer(e0, l);
    encode_head(e0);
  }
  const double encode_ms = tenc.ms();
  e0.commit();
  static const float pf_reach_min = (float)env_f("MACSEEK_VERIFY_PF_REACH", 0.50);
  if (l0_pred_on && !P.mem_pressure.load(std::memory_order_relaxed)) {
    int l0_ids[48], l0_cnt = 0;
    uint8_t seen[384] = {};
    for (int t = 0; t < n; t++) {
      if (t > 0 && draft_reach && draft_reach[t] < pf_reach_min) continue;
      if ((uint32_t)toks[t] >= P.l0_tab.size()) continue;
      const auto& ent = P.l0_tab[(uint32_t)toks[t]];
      if (ent.tok == toks[t]) {
        for (int k = 0; k < 6; k++) {
          int id = ent.ids[k];
          if (!seen[id]) { seen[id] = 1; l0_ids[l0_cnt++] = id; }
        }
      }
    }
    if (l0_cnt > 0) cache_->prefetch(0, l0_ids, l0_cnt);
  }
  bool eng0_sig = !engram_split_sync, eng1_sig = !engram_split_sync;
  if (!engram_split_sync) {
    Timer tw_e;
    tk0.wait(); tk1.wait();
    veng.signaledValue = ev_eng0;
    engram_ms += tw_e.ms();
  } else if (cfg_.engram_layers[0] == 0) {
    Timer tw_e;
    tk0.wait();
    veng.signaledValue = ev_eng0;
    eng0_sig = true;
    engram_ms += tw_e.ms();
  }

  // 4) CPU handshake loop across all 40 layers: deduplicate experts, single batch ensure(), fill tables, prefetch l+1
  double wait_ms = 0, exp_ms = 0;
  static const bool lease_release_early = env_int("MACSEEK_LEASE_RELEASE_EARLY", 1) != 0;
  ExpertLease active_lease;
  std::vector<ExpertLease> leases;
  if (!lease_release_early) leases.reserve(cfg_.n_layers);
  int layer_rids[40][48];  // saved per layer so we commit LFU only for accepted tokens 1..keep-1
  auto v_pf_policy_for = [&](int layer) {
    const uint64_t slot_bytes = cache_->classes()[cache_->layer_class(layer)].slot_bytes;
    return resolve_prefetch_policy(v_pf_env, slot_bytes);
  };
  auto prefetch_next_n = [&](int l) {
    if (!pred_on || l + 1 >= cfg_.n_layers || P.mem_pressure.load(std::memory_order_relaxed)) return;
    const PrefetchPolicy pf_pol = v_pf_policy_for(l + 1);
    const float* bias = (const float*)P.L[l + 1].bias.b.cpu();
    const float* bema = pred_bias_alpha > 0.f ? P.pred_adapt.bias_ema[l + 1] : nullptr;
    if (pred_bias_alpha > 0.f) {
      memcpy(P.pred_adapt.last_plog[l + 1], V.plog.cpu(), 384 * sizeof(float));
      P.pred_adapt.has_plog[l + 1] = true;
    }
    uint8_t votes[384] = {};
    float best_sc[384];
    int cand_ids[64], cand_cnt = 0;
    for (int t = 0; t < n; t++) {
      if (t > 0 && draft_reach && draft_reach[t] < pf_reach_min) continue;
      const int k_per = (t == 0) ? std::min(pf_pol.pred_k, 8) : std::min(pf_pol.pred_k, 6);
      const float* lg = (const float*)V.plog.cpu() + (size_t)t * 384;
      std::pair<float, int> sc[384];
      for (int x = 0; x < 384; x++) {
        float v = bema ? (lg[x] + bema[x]) : lg[x];
        float sp = v > 20.f ? v : std::log1p(std::exp(v));
        sc[x] = {std::sqrt(sp) + bias[x], x};
      }
      std::partial_sort(sc, sc + k_per, sc + 384, [](auto& a, auto& b) { return a.first > b.first; });
      for (int r = 0; r < k_per; r++) {
        int id = sc[r].second;
        if (votes[id] == 0) { best_sc[id] = sc[r].first; cand_ids[cand_cnt++] = id; }
        else if (sc[r].first > best_sc[id]) best_sc[id] = sc[r].first;
        votes[id]++;
      }
    }
    if (cand_cnt > 1) {
      std::sort(cand_ids, cand_ids + cand_cnt, [&](int a, int b) {
        return votes[a] != votes[b] ? votes[a] > votes[b] : best_sc[a] > best_sc[b];
      });
    }
    static const auto vpf_max_issue_opt = PrefetchEnvConfig::opt_env_int("MACSEEK_VERIFY_PF_MAX_ISSUE");
    const int vpf_max_issue = vpf_max_issue_opt.value_or(2);
    const int max_pf = std::min(cand_cnt, 8 + 2 * n);
    const int d1_max_issue = (!vpf_max_issue_opt.has_value() && pf_pol.pred_max_miss > 0)
                                 ? pf_pol.pred_max_miss
                                 : (vpf_max_issue > 0 ? vpf_max_issue + n : 0);
    if (max_pf > 0) cache_->prefetch(l + 1, cand_ids, max_pf, d1_max_issue);
    if (verify_pred_d2 && l + 2 < cfg_.n_layers) {
      const PrefetchPolicy pf_pol2 = v_pf_policy_for(l + 2);
      const float* bias2 = (const float*)P.L[l + 2].bias.b.cpu();
      const float* bema2 = pred_bias_alpha > 0.f ? P.pred_adapt.bias_ema[l + 2] : nullptr;
      uint8_t v2[384] = {};
      float bs2[384];
      int c2[64], cc2 = 0;
      for (int t = 0; t < n; t++) {
        if (t > 0 && draft_reach && draft_reach[t] < pf_reach_min) continue;
        const int kp = std::min(verify_pred_k2, 6);
        const float* lg2 = (const float*)V.plog2.cpu() + (size_t)t * 384;
        std::pair<float, int> sc[384];
        for (int x = 0; x < 384; x++) {
          float v = bema2 ? (lg2[x] + bema2[x]) : lg2[x];
          float sp = v > 20.f ? v : std::log1p(std::exp(v));
          sc[x] = {std::sqrt(sp) + bias2[x], x};
        }
        std::partial_sort(sc, sc + kp, sc + 384, [](auto& a, auto& b) { return a.first > b.first; });
        for (int r = 0; r < kp; r++) {
          int id = sc[r].second;
          if (v2[id] == 0) { bs2[id] = sc[r].first; c2[cc2++] = id; }
          else if (sc[r].first > bs2[id]) bs2[id] = sc[r].first;
          v2[id]++;
        }
      }
      if (cc2 > 1) {
        std::sort(c2, c2 + cc2, [&](int a, int b) { return v2[a] != v2[b] ? v2[a] > v2[b] : bs2[a] > bs2[b]; });
      }
      const int max_pf2 = std::min(cc2, verify_pred_k2 + n);
      const int d2_max_issue = (!vpf_max_issue_opt.has_value() && pf_pol2.pred_max_miss > 0)
                                   ? std::min(2, pf_pol2.pred_max_miss)
                                   : (vpf_max_issue > 0 ? 2 : 0);
      if (max_pf2 > 0) cache_->prefetch(l + 2, c2, max_pf2, d2_max_issue);
    }
  };

  for (int l = 0; l < cfg_.n_layers; l++) {
    Timer tw;
    while (vrdy.signaledValue < b0 + 1 + (uint64_t)l) {}
    wait_ms += tw.ms();
    if (lease_release_early && l > 0) active_lease.release();
    Timer tx;
    const int* rids = (const int*)V.rids.cpu();
    memcpy(layer_rids[l], rids, (size_t)n * 6 * sizeof(int));
    int uniq_ids[48];
    int n_uniq = 0;
    int tk_to_u[48];
    int n_firm = 0;
    for (int i = 0; i < n * 6; i++) {
      int id = rids[i];
      int u = -1;
      for (int j = 0; j < n_uniq; j++) if (uniq_ids[j] == id) { u = j; break; }
      if (u < 0) { u = n_uniq; uniq_ids[n_uniq++] = id; }
      tk_to_u[i] = u;
      if (i == 5) n_firm = n_uniq;  // token 0 is always accepted; tokens 1..n-1 are speculative until verified!
    }
    ExpertLease lease = cache_->ensure(l, uniq_ids, n_uniq, n_firm);
    uint64_t* ptbl = (uint64_t*)((char*)V.ptr_tbl.cpu() + (size_t)l * 4096);
    static_assert(136 * sizeof(q::UniqueGuDesc) <= 8192, "uniq_tbl fits u1 + uM + u2 + u3 + u5");
    q::UniqueGuDesc tmp_u[48];
    for (int u = 0; u < n_uniq; u++) {
      tmp_u[u].g = lease.views[u].gpu[0];
      tmp_u[u].u = lease.views[u].gpu[1];
      tmp_u[u].n_uses = 0;
      tmp_u[u].pad = 0;
    }
    for (int t = 0; t < n; t++) {
      for (int k = 0; k < 6; k++) {
        const int i = t * 6 + k;
        const int u = tk_to_u[i];
        ptbl[i * 3 + 0] = lease.views[u].gpu[0];
        ptbl[i * 3 + 1] = lease.views[u].gpu[1];
        ptbl[i * 3 + 2] = lease.views[u].gpu[2];
        tmp_u[u].tk[tmp_u[u].n_uses++] = (uint32_t)((t << 4) | k);
      }
    }
    q::UniqueGuDesc* utbl1 = (q::UniqueGuDesc*)((char*)V.uniq_tbl.cpu() + (size_t)l * 8192);
    q::UniqueGuDesc* utblM = utbl1 + 48;
    q::UniqueGuDesc* utbl2 = utbl1 + 72;
    q::UniqueGuDesc* utbl3 = utbl1 + 96;
    q::UniqueGuDesc* utbl5 = utbl1 + 112;
    uint32_t n_u1 = 0, n_uM = 0, n_u2 = 0, n_u3 = 0, n_u5 = 0;
    for (int u = 0; u < n_uniq; u++) {
      if (tmp_u[u].n_uses == 1u) utbl1[n_u1++] = tmp_u[u];
      else if (tmp_u[u].n_uses >= 2u) {
        utblM[n_uM++] = tmp_u[u];
        if (tmp_u[u].n_uses == 2u) utbl2[n_u2++] = tmp_u[u];
        else utbl3[n_u3++] = tmp_u[u];
        if (tmp_u[u].n_uses >= 5u) utbl5[n_u5++] = tmp_u[u];
      }
    }
    uint32_t* ind = (uint32_t*)((char*)V.ind_tbl.cpu() + (size_t)l * 64);
    constexpr uint32_t kGuTiles = (q::kExpertInter + 7) / 8;  // 288
    ind[0] = kGuTiles * n_u1; ind[1] = 1u; ind[2] = 1u;
    ind[3] = kGuTiles * n_uM; ind[4] = 1u; ind[5] = 1u;
    ind[6] = kGuTiles * n_u2; ind[7] = 1u; ind[8] = 1u;
    ind[9] = kGuTiles * n_u3; ind[10] = 1u; ind[11] = 1u;
    ind[12] = kGuTiles * n_u5; ind[13] = 1u; ind[14] = 1u;
    auto post_layer = [&]() {
      if (l == 0 && l0_pred_on) {
        for (int t = 0; t < n; t++) {
          if ((uint32_t)toks[t] >= P.l0_tab.size()) continue;
          auto& ent = P.l0_tab[(uint32_t)toks[t]];
          ent.tok = toks[t];
          for (int k = 0; k < 6; k++) ent.ids[k] = (int16_t)layer_rids[l][t * 6 + k];
        }
      }
      if (pred_bias_alpha > 0.f) P.pred_adapt.update_bias(l, (const float*)P.asc.router_logits.cpu(), pred_bias_alpha);
      prefetch_next_n(l);
    };
    const int pf_l = (l + 1 < cfg_.n_layers) ? (l + 1) : l;
    const bool v_late_pf = v_pf_policy_for(pf_l).verify_late_pf;
    if (!lease.ticket) {
      vgo.signaledValue = b0 + 1 + (uint64_t)l;
      if (two_phase) vgo_dn.signaledValue = b0 + 1 + (uint64_t)l;
      if (pf_cancel) cache_->cancel_unused_prefetches(l);
      post_layer();
    } else if (two_phase) {
      if (pf_cancel) cache_->cancel_unused_prefetches(l);
      if (!v_late_pf) post_layer();
      lease.wait_gu();
      vgo.signaledValue = b0 + 1 + (uint64_t)l;     // release routed gate+up IMMEDIATELY while SSD reads down!
      if (v_late_pf) post_layer();                  // run softmax/prefetch_next_n in parallel with GPU RoutedGu!
      lease.wait();
      vgo_dn.signaledValue = b0 + 1 + (uint64_t)l;  // release routed down
    } else {
      if (pf_cancel) cache_->cancel_unused_prefetches(l);
      post_layer();
      lease.wait();
      vgo.signaledValue = b0 + 1 + (uint64_t)l;
    }
    if (lease_release_early) active_lease = std::move(lease);
    else leases.push_back(std::move(lease));
    exp_ms += tx.ms();
    if (engram_split_sync) {
      if (!eng0_sig && l == cfg_.engram_layers[0] - 1) {
        Timer tw_e;
        tk0.wait();
        veng.signaledValue = ev_eng0;
        eng0_sig = true;
        engram_ms += tw_e.ms();
      }
      if (!eng1_sig && l == cfg_.engram_layers[1] - 1) {
        Timer tw_e;
        tk1.wait();
        veng.signaledValue = ev_eng1;
        eng1_sig = true;
        engram_ms += tw_e.ms();
      }
    }
    if (do_2cb && l == 0) {
      // Encode & commit CB2 (L2..L39 + head) in parallel with GPU executing L0 RoutedDown + engram_kv + L1!
      e1 = std::make_unique<Enc>();
      e1->between([&](void* cb) { [(__bridge id<MTLCommandBuffer>)cb encodeWaitForEvent:vchain value:vc]; });
      for (int ll = 2; ll < cfg_.n_layers; ll++) encode_layer(*e1, ll);
      encode_head(*e1);
      e1->commit();
    }
  }
  if (engram_split_sync) {
    if (!eng0_sig) { Timer tw_e; tk0.wait(); veng.signaledValue = ev_eng0; eng0_sig = true; engram_ms += tw_e.ms(); }
    if (!eng1_sig) { Timer tw_e; tk1.wait(); veng.signaledValue = ev_eng1; eng1_sig = true; engram_ms += tw_e.ms(); }
  }

  Timer tw_tail;
  if (e1) e1->wait();
  e0.wait();
  active_lease.release();
  leases.clear();
  wait_ms += tw_tail.ms();
  const double gpu_ms = e0.gpu_ms() + (e1 ? e1->gpu_ms() : 0.0);

  const uint32_t* argp = (const uint32_t*)V.arg.cpu();
  for (int t = 0; t < n; t++) out_toks[t] = (int32_t)argp[t];
  if (out_margins) {
    const float* sp = (const float*)P.asc.sample_part.cpu();
    for (int t = 0; t < n; t++) out_margins[t] = argmax_chunk_margin(sp, t);
  }

  // 5) Exact greedy verification + < 3 us CPU commit/rollback
  int keep = 1;
  while (keep < n && out_toks[keep - 1] == toks[keep]) keep++;
  // Commit LFU access counts ONLY for accepted draft tokens (1..keep-1); rejected drafts stay cold for instant FIFO eviction!
  if (keep > 1) {
    for (int l = 0; l < cfg_.n_layers; l++) {
      int acc_ids[42], acc_cnt = 0;
      for (int t = 1; t < keep; t++) {
        for (int k = 0; k < 6; k++) {
          int id = layer_rids[l][t * 6 + k];
          bool dup = false;
          for (int j = 0; j < 6; j++) if (layer_rids[l][j] == id) { dup = true; break; }
          if (!dup) for (int j = 0; j < acc_cnt; j++) if (acc_ids[j] == id) { dup = true; break; }
          if (!dup) acc_ids[acc_cnt++] = id;
        }
      }
      if (acc_cnt > 0) cache_->commit_access(l, acc_ids, acc_cnt);
    }
  }

  commit_verify_state(keep);
  const LayerStats st1 = cache_->total_stats();
  prof_.tokens += keep;
  prof_.total_ms += tt.ms();
  prof_.gpu_wait_ms += wait_ms;
  prof_.expert_ms += exp_ms;
  prof_.encode_ms += encode_ms;
  prof_.engram_ms += engram_ms;
  prof_.gpu_ms += gpu_ms;
  prof_.io_stall_ms += st1.stall_ms - st0.stall_ms;
  prof_.io_bytes += st1.bytes_read - st0.bytes_read;
  return keep;
}

// ---------------------------------------------------------------- snapshot ----
namespace {

struct Fnv1a64 {
  uint64_t h = 14695981039346656037ull;
  void update(const void* data, size_t n) {
    const auto* p = (const uint8_t*)data;
    for (size_t i = 0; i < n; i++) {
      h ^= p[i];
      h *= 1099511628211ull;
    }
  }
  template <typename T>
  void update_val(const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    update(&v, sizeof(T));
  }
  void update_f32(float v) {
    const float norm = (v == 0.f) ? 0.f : v;
    const uint32_t bits = std::bit_cast<uint32_t>(norm);
    update_val(bits);
  }
  void update_vec(const std::vector<int>& v) {
    const uint64_t n = v.size();
    update_val(n);
    for (int x : v) {
      const int32_t x32 = x;
      update_val(x32);
    }
  }
  uint64_t digest() const { return h; }
};

struct WideHash64 {
  static constexpr uint64_t kP1 = 11400714785074694791ull;
  static constexpr uint64_t kP2 = 14029467366897019727ull;
  static constexpr uint64_t kP3 = 1609587929392839161ull;
  static constexpr uint64_t kP5 = 2870177450012600261ull;

  uint64_t s0 = kP1 + kP2;
  uint64_t s1 = kP2;
  uint64_t s2 = 0;
  uint64_t s3 = 0ull - kP1;
  uint64_t total_len = 0;

  static uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
  }

  static uint64_t round64(uint64_t acc, uint64_t input) {
    acc ^= input * kP2;
    acc = rotl64(acc, 31);
    acc *= kP1;
    return acc;
  }

  void update(const void* data, size_t n) {
    const auto* p = (const uint8_t*)data;
    total_len += n;

    uint64_t v0 = s0, v1 = s1, v2 = s2, v3 = s3;
    while (n >= 32) {
      uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
      std::memcpy(&w0, p + 0, 8);
      std::memcpy(&w1, p + 8, 8);
      std::memcpy(&w2, p + 16, 8);
      std::memcpy(&w3, p + 24, 8);
      v0 = round64(v0, w0);
      v1 = round64(v1, w1);
      v2 = round64(v2, w2);
      v3 = round64(v3, w3);
      p += 32;
      n -= 32;
    }
    while (n >= 8) {
      uint64_t w = 0;
      std::memcpy(&w, p, 8);
      v0 = round64(v0, w);
      p += 8;
      n -= 8;
    }
    while (n > 0) {
      v0 ^= (uint64_t)(*p++) * kP5;
      v0 = rotl64(v0, 11) * kP1;
      n--;
    }
    s0 = v0;
    s1 = v1;
    s2 = v2;
    s3 = v3;
  }

  template <typename T>
  void update_val(const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    update(&v, sizeof(T));
  }

  uint64_t digest() const {
    uint64_t h = rotl64(s0, 1) + rotl64(s1, 7) + rotl64(s2, 12) + rotl64(s3, 18);
    h ^= total_len;
    h ^= h >> 33;
    h *= kP2;
    h ^= h >> 29;
    h *= kP3;
    h ^= h >> 32;
    return h;
  }
};

bool write_exact(std::ofstream& f, const void* src, size_t n) {
  const auto* p = (const char*)src;
  size_t rem = n;
  while (rem > 0) {
    constexpr size_t kMaxChunk = 1ull << 30;
    const std::streamsize chunk = (std::streamsize)std::min(rem, kMaxChunk);
    f.write(p, chunk);
    if (!f) return false;
    p += chunk;
    rem -= (size_t)chunk;
  }
  return true;
}

bool read_exact(std::ifstream& f, void* dst, size_t n) {
  auto* p = (char*)dst;
  size_t rem = n;
  while (rem > 0) {
    constexpr size_t kMaxChunk = 1ull << 30;
    const std::streamsize chunk = (std::streamsize)std::min(rem, kMaxChunk);
    f.read(p, chunk);
    if (!f || f.gcount() != chunk) return false;
    p += chunk;
    rem -= (size_t)chunk;
  }
  return true;
}

}  // namespace

uint64_t state_config_fingerprint(const Config& cfg) {
  Fnv1a64 h;
  // Config fields (src/model/config.hpp)
  h.update_val<int32_t>(cfg.n_layers);
  h.update_val<int32_t>(cfg.dim);
  h.update_val<int32_t>(cfg.vocab);
  h.update_f32(cfg.norm_eps);
  h.update_vec(cfg.compress_ratio);
  h.update_vec(cfg.kv_sources);
  h.update_vec(cfg.index_sources);
  h.update_vec(cfg.engram_layers);
  // Attention layout constants (src/kernels/attn.hpp:L12-L14)
  h.update_val<int32_t>(attn::kLayers);
  h.update_val<int32_t>(attn::kD);
  h.update_val<int32_t>(attn::kRD);
  h.update_val<int32_t>(attn::kH);
  h.update_val<int32_t>(attn::kWin);
  h.update_val<int32_t>(attn::kIH);
  h.update_val<int32_t>(attn::kID);
  h.update_val<int32_t>(attn::kTopk);
  h.update_val<int32_t>(attn::kCandBlocks);
  h.update_val<int32_t>(attn::kCandBS);
  h.update_val<int32_t>(attn::kRowPad);
  return h.h;
}

void pack_hasher_state(const EngramHasher::State& hs, uint8_t out[kHasherStateBytes]) {
  static_assert(sizeof(hs.hist) == 12 && sizeof(hs.pos) == 8 && kHasherStateBytes == 20);
  memcpy(out + 0, &hs.hist[0], 4);
  memcpy(out + 4, &hs.hist[1], 4);
  memcpy(out + 8, &hs.hist[2], 4);
  memcpy(out + 12, &hs.pos, 8);
}

EngramHasher::State unpack_hasher_state(const uint8_t in[kHasherStateBytes]) {
  EngramHasher::State hs{};
  memcpy(&hs.hist[0], in + 0, 4);
  memcpy(&hs.hist[1], in + 4, 4);
  memcpy(&hs.hist[2], in + 8, 4);
  memcpy(&hs.pos, in + 12, 8);
  return hs;
}

bool save_state_file(const std::string& path, const Config& cfg, const attn::State& ast,
                     const EngramHasher::State& hs, int pos) {
  if (pos < 0 || pos > ast.opt.max_pos || hs.pos != (int64_t)pos) return false;
  auto spans = attn::persistent_state(ast, pos);
  if (spans.empty()) return false;

  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return false;

  const uint64_t hdr[5] = {
      kStateMagic,
      kStateVersion,
      state_config_fingerprint(cfg),
      (uint64_t)pos,
      (uint64_t)spans.size(),
  };
  if (!write_exact(f, hdr, sizeof(hdr))) return false;

  uint8_t hs_buf[kHasherStateBytes] = {};
  pack_hasher_state(hs, hs_buf);
  if (!write_exact(f, hs_buf, sizeof(hs_buf))) return false;

  WideHash64 cksum;
  cksum.update(hs_buf, sizeof(hs_buf));

  for (const auto& s : spans) {
    const uint64_t b = (uint64_t)s.bytes;
    if (!write_exact(f, &b, sizeof(b))) return false;
    cksum.update_val(b);
    if (s.bytes > 0) {
      const void* ptr = s.buf.cpu();
      if (!ptr) return false;
      if (!write_exact(f, ptr, s.bytes)) return false;
      cksum.update(ptr, s.bytes);
    }
  }

  const uint64_t payload_cksum = cksum.digest();
  if (!write_exact(f, &payload_cksum, sizeof(payload_cksum))) return false;
  return (bool)f;
}

bool load_state_file(const std::string& path, const Config& cfg, attn::State& ast,
                     EngramHasher::State& hs, int& pos,
                     const std::function<void()>& before_mutate,
                     const std::function<void()>& on_mid_load_error) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const std::streampos end_pos = f.tellg();
  if (end_pos < 0) return false;
  const uint64_t file_size = (uint64_t)end_pos;
  f.seekg(0, std::ios::beg);
  if (!f) return false;

  uint64_t hdr[5] = {};
  if (!read_exact(f, hdr, sizeof(hdr))) return false;
  if (hdr[0] != kStateMagic || (hdr[1] != kStateVersion && hdr[1] != kStateVersionV2)) return false;
  if (hdr[2] != state_config_fingerprint(cfg)) return false;

  const int max_pos = ast.opt.max_pos;
  if (max_pos < 0 || hdr[3] > (uint64_t)max_pos) return false;
  const int loaded_pos = (int)hdr[3];

  auto spans = attn::persistent_state(ast, loaded_pos);
  if (spans.empty() || hdr[4] != (uint64_t)spans.size()) return false;

  constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
  uint64_t expected_size = sizeof(hdr) + kHasherStateBytes + sizeof(uint64_t);
  for (const auto& s : spans) {
    if (expected_size > kMaxU64 - sizeof(uint64_t)) return false;
    expected_size += sizeof(uint64_t);
    if (expected_size > kMaxU64 - (uint64_t)s.bytes) return false;
    expected_size += (uint64_t)s.bytes;
  }
  if (file_size != expected_size) return false;

  uint8_t hs_buf[kHasherStateBytes] = {};
  if (!read_exact(f, hs_buf, sizeof(hs_buf))) return false;
  const EngramHasher::State loaded_hs = unpack_hasher_state(hs_buf);
  if (loaded_hs.pos != (int64_t)loaded_pos) return false;

  // All header/size/hasher pre-checks passed; commit point for mutating live state.
  auto fail_mid_load = [&]() -> bool {
    if (on_mid_load_error) {
      on_mid_load_error();
    } else {
      attn::reset(ast);
      hs = EngramHasher::State{};
      pos = 0;
    }
    return false;
  };

  if (before_mutate) before_mutate();

  auto stream_and_verify = [&](auto& cksum) -> bool {
    cksum.update(hs_buf, sizeof(hs_buf));
    for (auto& s : spans) {
      uint64_t b = 0;
      if (!read_exact(f, &b, sizeof(b)) || b != (uint64_t)s.bytes) return false;
      cksum.update_val(b);
      if (s.bytes > 0) {
        void* ptr = s.buf.cpu();
        if (!ptr || !read_exact(f, ptr, s.bytes)) return false;
        cksum.update(ptr, s.bytes);
      }
    }
    uint64_t stored_cksum = 0;
    if (!read_exact(f, &stored_cksum, sizeof(stored_cksum)) || stored_cksum != cksum.digest()) {
      return false;
    }
    return true;
  };

  const bool ok = (hdr[1] == kStateVersion)
      ? [&]() { WideHash64 c; return stream_and_verify(c); }()
      : [&]() { Fnv1a64 c; return stream_and_verify(c); }();
  if (!ok) return fail_mid_load();

  attn::reset_tail(ast, loaded_pos);
  hs = loaded_hs;
  pos = loaded_pos;
  return true;
}

std::shared_ptr<MemState> snapshot_state(const attn::State& ast, const EngramHasher::State& hs, int pos) {
  if (pos < 0 || pos > ast.opt.max_pos || hs.pos != (int64_t)pos) return nullptr;
  auto spans = attn::persistent_state(ast, pos);
  if (spans.empty()) return nullptr;

  auto st = std::make_shared<MemState>();
  st->pos = pos;
  uint8_t hs_buf[kHasherStateBytes] = {};
  pack_hasher_state(hs, hs_buf);
  st->hasher.assign((const char*)hs_buf, (const char*)hs_buf + kHasherStateBytes);
  st->spans.reserve(spans.size());
  for (const auto& sp : spans) {
    if (sp.bytes > 0) {
      const char* ptr = (const char*)sp.buf.cpu();
      if (!ptr) return nullptr;
      st->spans.emplace_back(ptr, ptr + sp.bytes);
    } else {
      st->spans.emplace_back();
    }
  }
  return st;
}

bool restore_state(const MemState& st, attn::State& ast, EngramHasher::State& hs, int& pos,
                   const std::function<void()>& before_mutate) {
  if (st.pos < 0 || st.pos > ast.opt.max_pos) return false;
  if (st.hasher.size() != kHasherStateBytes) return false;
  const EngramHasher::State loaded_hs = unpack_hasher_state((const uint8_t*)st.hasher.data());
  if (loaded_hs.pos != (int64_t)st.pos) return false;

  auto spans = attn::persistent_state(ast, st.pos);
  if (spans.empty() || spans.size() != st.spans.size()) return false;
  for (size_t i = 0; i < spans.size(); i++) {
    if (spans[i].bytes != st.spans[i].size()) return false;
    if (spans[i].bytes > 0 && !spans[i].buf.cpu()) return false;
  }

  if (before_mutate) before_mutate();
  for (size_t i = 0; i < spans.size(); i++) {
    if (spans[i].bytes > 0) memcpy(spans[i].buf.cpu(), st.spans[i].data(), spans[i].bytes);
  }
  attn::reset_tail(ast, st.pos);
  hs = loaded_hs;
  pos = st.pos;
  return true;
}

bool Model::save_state(const std::string& path) const {
  return save_state_file(path, cfg_, p_->ast, hasher_->state(), pos_);
}

uint64_t Model::weights_fingerprint() const {
  Fnv1a64 h;
  const uint64_t cfg_fp = state_config_fingerprint(cfg_);
  h.update_val<uint64_t>(cfg_fp);
  static constexpr char kDomain[] = "macseek-model-files-v1";
  h.update(kDomain, sizeof(kDomain) - 1);
  auto add_file = [&](const std::string& p) {
    h.update_val<uint64_t>((uint64_t)p.size());
    h.update(p.data(), p.size());
    struct stat st{};
    uint64_t sz = 0;
    int64_t sec = 0, nsec = 0;
    if (stat(p.c_str(), &st) == 0) {
      sz = (uint64_t)st.st_size;
      sec = (int64_t)st.st_mtime;
#ifdef __APPLE__
      nsec = (int64_t)st.st_mtimespec.tv_nsec;
#else
      nsec = (int64_t)st.st_mtim.tv_nsec;
#endif
    }
    h.update_val<uint64_t>(sz);
    h.update_val<int64_t>(sec);
    h.update_val<int64_t>(nsec);
  };
  if (g_)
    for (int i = 0; i < g_->n_splits(); i++) add_file(g_->path(i));
  if (engram_g_) add_file(engram_g_->path(0));
  return h.digest();
}

bool Model::load_state(const std::string& path) {
  EngramHasher::State hs = hasher_->state();
  int new_pos = pos_;
  if (!load_state_file(
          path, cfg_, p_->ast, hs, new_pos,
          [&]() {
            p_->pre.clear();
            kv_epoch_++;
          },
          [&]() { reset(); })) {
    return false;
  }
  hasher_->set_state(hs);
  pos_ = new_pos;
  return true;
}

std::shared_ptr<MemState> Model::snapshot() const {
  return snapshot_state(p_->ast, hasher_->state(), pos_);
}

bool Model::restore(const MemState& st) {
  EngramHasher::State hs = hasher_->state();
  int new_pos = pos_;
  if (!restore_state(st, p_->ast, hs, new_pos, [&]() {
        p_->pre.clear();
        kv_epoch_++;
      })) {
    return false;
  }
  hasher_->set_state(hs);
  pos_ = new_pos;
  return true;
}

std::shared_ptr<RollbackCheckpoint> checkpoint_state(const attn::State& ast, const EngramHasher::State& hs, int pos,
                                                     uint64_t kv_epoch) {
  if (pos < 0 || pos > ast.opt.max_pos || hs.pos != (int64_t)pos) return nullptr;

  auto ckpt = std::make_shared<RollbackCheckpoint>();
  ckpt->pos = pos;
  ckpt->epoch = kv_epoch;
  ckpt->hasher.assign((const char*)&hs, (const char*)&hs + sizeof hs);

  size_t win_bytes = 0;
  for (int L = 0; L < attn::kLayers; L++) {
    if (ast.win[L].size > 0 && !ast.win[L].cpu()) return nullptr;
    win_bytes += ast.win[L].size;
  }
  ckpt->win.resize(win_bytes);
  size_t off = 0;
  for (int L = 0; L < attn::kLayers; L++) {
    if (ast.win[L].size > 0) memcpy(ckpt->win.data() + off, ast.win[L].cpu(), ast.win[L].size);
    off += ast.win[L].size;
  }

  size_t cst_bytes = 0;
  for (int i = 0; i < 4; i++) {
    if (ast.cst[i].size > 0 && !ast.cst[i].cpu()) return nullptr;
    cst_bytes += ast.cst[i].size;
  }
  ckpt->cst.resize(cst_bytes);
  off = 0;
  for (int i = 0; i < 4; i++) {
    if (ast.cst[i].size > 0) memcpy(ckpt->cst.data() + off, ast.cst[i].cpu(), ast.cst[i].size);
    off += ast.cst[i].size;
  }
  return ckpt;
}

bool rollback_state(RollbackCheckpoint& ckpt, attn::State& ast, EngramHasher::State& hs, int& pos, uint64_t& kv_epoch,
                    const std::function<void()>& before_mutate) {
  if (ckpt.epoch != kv_epoch) return false;
  if (ckpt.pos < 0 || ckpt.pos > ast.opt.max_pos || pos < ckpt.pos) return false;
  if (ckpt.hasher.size() != sizeof(EngramHasher::State)) return false;

  EngramHasher::State loaded_hs;
  memcpy(&loaded_hs, ckpt.hasher.data(), sizeof loaded_hs);
  if (loaded_hs.pos != (int64_t)ckpt.pos) return false;

  size_t win_bytes = 0;
  for (int L = 0; L < attn::kLayers; L++) {
    if (ast.win[L].size > 0 && !ast.win[L].cpu()) return false;
    win_bytes += ast.win[L].size;
  }
  size_t cst_bytes = 0;
  for (int i = 0; i < 4; i++) {
    if (ast.cst[i].size > 0 && !ast.cst[i].cpu()) return false;
    cst_bytes += ast.cst[i].size;
  }
  if (ckpt.win.size() != win_bytes || ckpt.cst.size() != cst_bytes) return false;

  if (before_mutate) before_mutate();
  size_t off = 0;
  for (int L = 0; L < attn::kLayers; L++) {
    if (ast.win[L].size > 0) memcpy(ast.win[L].cpu(), ckpt.win.data() + off, ast.win[L].size);
    off += ast.win[L].size;
  }
  off = 0;
  for (int i = 0; i < 4; i++) {
    if (ast.cst[i].size > 0) memcpy(ast.cst[i].cpu(), ckpt.cst.data() + off, ast.cst[i].size);
    off += ast.cst[i].size;
  }
  attn::reset_tail(ast, ckpt.pos);
  hs = loaded_hs;
  pos = ckpt.pos;
  kv_epoch++;
  ckpt.epoch = kv_epoch;
  return true;
}

std::shared_ptr<RollbackCheckpoint> Model::checkpoint() const {
  return checkpoint_state(p_->ast, hasher_->state(), pos_, kv_epoch_);
}

bool Model::rollback(RollbackCheckpoint& ckpt) {
  EngramHasher::State hs = hasher_->state();
  int new_pos = pos_;
  uint64_t new_epoch = kv_epoch_;
  if (!rollback_state(ckpt, p_->ast, hs, new_pos, new_epoch, [&]() { p_->pre.clear(); })) {
    return false;
  }
  hasher_->set_state(hs);
  pos_ = new_pos;
  kv_epoch_ = new_epoch;
  return true;
}

int Model::max_pos() const { return p_->ast.opt.max_pos; }

std::string Model::stats_report() const {
  std::string s = cache_->stats_report();
  if (env_int("MACSEEK_PRED_DBG", 0)) {
    s += "\npred_rank_acc (layer: r0..r7):\n";
    for (int l = 1; l < cfg_.n_layers; l++) {
      char buf[160];
      const auto& a = p_->pred_adapt.rank_acc[l];
      snprintf(buf, sizeof buf, "  L%02d: %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f\n",
               l, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
      s += buf;
    }
  }
  return s;
}

std::string PrefillProfile::str() const {
  char b[512];
  snprintf(b, sizeof b, "prefill: %ld tok in %d chunks, %.1f tok/s | per chunk ms: total %.0f engram %.0f main_gpu %.0f main_wait %.0f "
           "moe %.0f moe_gpu %.0f route %.1f | io %.2f GB/chunk | experts/chunk %.0f groups/chunk %.1f",
           tokens, chunks, tokens / (total_ms / 1e3), total_ms / chunks, engram_ms / chunks, main_gpu_ms / chunks,
           main_wait_ms / chunks, moe_ms / chunks, moe_gpu_ms / chunks, route_ms / chunks, io_bytes / 1e9 / chunks,
           (double)experts_used / chunks, (double)groups / chunks);
  return b;
}

}  // namespace ms::ds41
