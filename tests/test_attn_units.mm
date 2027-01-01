// Unit tests: quant-dequant sims (bit-exact), rope tables, top-k selection, indexer decode scoring, sparse attention.
#include "attn_test_util.hpp"
#include <algorithm>
#include <set>

using namespace at;

static void test_quant() {
  printf("quant sims (bit-exact vs CPU reference)\n");
  auto& d = Device::get();
  const uint32_t n = 1 << 20;
  std::vector<float> x(n);
  Rng r(7);
  for (uint32_t b = 0; b < n; b += 32) {
    float sc = std::ldexp(1.0f, (int)r.uni(-30, 12));
    int kind = (int)r.uni(0, 10);
    for (int i = 0; i < 32; i++) {
      float v = r.normal(sc);
      if (kind == 0) v = 0;                                              // all-zero block
      if (kind == 1) v = std::ldexp((float)(int)r.uni(-64, 64) * 0.5f, (int)r.uni(-10, 4));  // many exact ties
      x[b + i] = v;
    }
  }
  Buffer g = d.alloc(n * 4);
  for (int mode = 0; mode < 3; mode++) {
    memcpy(g.cpu(), x.data(), n * 4);
    { Enc e; A::encode_quant_sim(e, g, n, mode); e.wait(); }
    std::vector<float> ref = x;
    if (mode == 0) R::fp8_sim(ref.data(), n);
    if (mode == 1) R::fp4_sim_e8m0(ref.data(), n);
    if (mode == 2) R::fp4_sim_e4m3(ref.data(), n);
    size_t bad = 0;
    const float* gp = (const float*)g.cpu();
    for (uint32_t i = 0; i < n; i++) if (memcmp(&gp[i], &ref[i], 4) != 0) { if (bad < 3) printf("    i=%u x=%a gpu=%a ref=%a\n", i, x[i], gp[i], ref[i]); bad++; }
    char msg[128]; snprintf(msg, sizeof msg, "mode %d: %zu / %u mismatches", mode, bad, n);
    check(bad == 0, msg);
  }
  // spot values of the formats
  check(R::round_e4m3(448) == 448 && R::round_e4m3(0x1p-10f) == 0 && R::round_e4m3(0x1.8p-10f) == 0x1p-9f &&
        R::round_e4m3(17) == 16 && R::round_e4m3(19) == 20, "e4m3 rounding spot checks");
  check(R::round_e2m1(0.25f) == 0 && R::round_e2m1(0.75f) == 1 && R::round_e2m1(2.5f) == 2 && R::round_e2m1(5) == 4 &&
        R::round_e2m1(5.5f) == 6, "e2m1 rounding spot checks");
}

static void test_topk() {
  printf("top-k selection (attn_topk_dec)\n");
  auto& d = Device::get();
  const int NMAX = 262144;
  Buffer sc = d.alloc(NMAX * 4), bl = d.alloc(2048 * 4), out = d.alloc(2048 * 4);
  auto run = [&](const std::vector<float>& v, int k) {
    memcpy(sc.cpu(), v.data(), v.size() * 4);
    Enc e;
    struct { int n, k, lm; } a{(int)v.size(), k, 0};
    e.set_pipeline("attn_topk_dec"); e.set_buffer(0, sc); e.set_buffer(1, bl); e.set_buffer(2, out); e.set_value(3, a);
    e.dispatch_groups(1, 1, 1, 1024); e.wait();
    std::vector<int> o((int*)out.cpu(), (int*)out.cpu() + k);
    return o;
  };
  auto expect = [&](const std::vector<float>& v, int k) {
    auto ref = R::topk_sorted(v, k);
    ref.resize(k, -1);
    return ref;
  };
  Rng r(3);
  struct Case { const char* name; int n, k, kind; } cases[] = {
      {"n=0", 0, 512, 0}, {"n=5", 5, 512, 0}, {"n=512", 512, 512, 0}, {"n=513", 513, 512, 0},
      {"n=100000 random", 100000, 512, 0}, {"n=200000 random", 200000, 512, 0}, {"n=262144 random", 262144, 512, 0},
      {"ties: all equal n=5000", 5000, 512, 1}, {"ties: few levels n=30000", 30000, 512, 2},
      {"with -inf holes n=50000", 50000, 512, 3}, {"blocks k=2048 n=25000", 25000, 2048, 0},
      {"negative scores n=10000", 10000, 512, 4}};
  for (auto& c : cases) {
    std::vector<float> v(c.n);
    for (int i = 0; i < c.n; i++) {
      v[i] = r.normal(1);
      if (c.kind == 1) v[i] = 1.5f;
      if (c.kind == 2) v[i] = (float)(int)r.uni(0, 8);
      if (c.kind == 3 && (i % 3)) v[i] = -INFINITY;
      if (c.kind == 4) v[i] = -std::fabs(v[i]) - 1;
    }
    if (c.n > 10) v[c.n / 2] = INFINITY;  // pinned element must always be selected
    auto g = run(v, c.k), e = expect(v, c.k);
    check(g == e, c.name);
  }
}

static void test_sparse() {
  printf("sparse attention (decode split-K and prefill-shaped) vs CPU reference\n");
  A::Options o; o.max_pos = 8192; o.max_chunk = 64;
  o.dec_sparse_packed = A::Options::from_env().dec_sparse_packed;
  A::State st; A::init(st, o);
  auto& d = Device::get();
  const int L = 3;  // ratio 2 layer (source 2)
  Rng r(11);
  // random window ring and compressed rows (any half values)
  uint16_t* ring = (uint16_t*)st.win[L].cpu();
  for (int i = 0; i < 128 * 512; i++) ring[i] = R::f32_to_f16(r.normal(1));
  uint16_t* ckv = (uint16_t*)st.ckv[0].cpu();
  const int crow = 3000;
  for (int i = 0; i < crow * 512; i++) ckv[i] = R::f32_to_f16(r.normal(1));
  Buffer q = d.alloc(64 * 512 * 4), sinks = d.alloc(64 * 4), out = d.alloc(64 * 512 * 4);
  float* qp = (float*)q.cpu();
  for (int i = 0; i < 64 * 512; i++) qp[i] = r.normal(0.1f);
  for (int i = 0; i < 64; i++) ((float*)sinks.cpu())[i] = r.normal(1);
  auto tab = R::rope_table(o.max_pos, true);
  for (int pos : {5, 127, 1000, 6000}) {
    for (int nvalid : {0, 7, 512}) {
      int* tk = (int*)st.topk.cpu();
      std::vector<int> ids;
      for (int i = 0; i < 512; i++) tk[i] = -1;
      for (int i = 0; i < nvalid; i++) { tk[i] = (int)r.uni(0, crow - 1); ids.push_back(tk[i]); }
      { Enc e; A::encode_sparse(e, st, L, q, sinks, out, pos, 1); e.wait(); }
      std::vector<const float*> rows;
      std::vector<std::vector<float>> store;
      store.reserve(700);
      for (int wp = std::max(0, pos - 127); wp <= pos; wp++) {
        store.emplace_back(512);
        for (int i = 0; i < 512; i++) store.back()[i] = h2f(ring[(size_t)(wp % 128) * 512 + i]);
        rows.push_back(store.back().data());
      }
      for (int id : ids) {
        store.emplace_back(512);
        for (int i = 0; i < 512; i++) store.back()[i] = h2f(ckv[(size_t)id * 512 + i]);
        rows.push_back(store.back().data());
      }
      std::vector<float> ref(64 * 512);
      R::sparse_attn(qp, &tab[(size_t)pos * 64], rows, (float*)sinks.cpu(), ref.data());
      ErrStat es; es.add((float*)out.cpu(), ref.data(), 64 * 512);
      char msg[160];
      snprintf(msg, sizeof msg, "decode pos=%d topk=%d: rel_rms %.2e rel_max %.2e", pos, nvalid, es.rel_rms(), es.rel_max());
      check(es.rel_rms() < 3e-3 && es.rel_max() < 1e-2, msg);
    }
  }
  // Fused last-TG combine vs 2-dispatch split-K combine (bit-identical for h8/h16, decode and batched verify)
  const int nver = 4, vpos = 6000;
  Buffer qn = d.alloc((size_t)nver * 64 * 512 * 4), out_ref = d.alloc((size_t)nver * 64 * 512 * 4);
  Buffer out_lc = d.alloc((size_t)nver * 64 * 512 * 4), ckv_chunk = d.alloc((size_t)nver * 512 * 2);
  for (int i = 0; i < nver * 64 * 512; i++) ((float*)qn.cpu())[i] = r.normal(0.1f);
  for (int i = 0; i < nver * 512; i++) ((uint16_t*)ckv_chunk.cpu())[i] = R::f32_to_f16(r.normal(1));
  int* tk = (int*)st.topk.cpu();
  for (int t = 0; t < nver; t++)
    for (int i = 0; i < 512; i++) tk[t * 512 + i] = (int)r.uni(0, crow - 1);
  for (int hg : {8, 16}) {
    st.opt.dec_heads_tg = hg;
    { Enc e; A::encode_sparse(e, st, L, q, sinks, out_ref, vpos, 1, false); e.wait(); }
    { Enc e; A::encode_sparse(e, st, L, q, sinks, out_lc, vpos, 1, true); e.wait(); }
    char msg[128];
    snprintf(msg, sizeof msg, "decode fused combine h%d bit-identical to split combine", hg);
    check(memcmp(out_ref.cpu(), out_lc.cpu(), 64 * 512 * 4) == 0, msg);
    { Enc e; A::encode_sparse_verify(e, st, L, qn, ckv_chunk, sinks, out_ref, vpos, nver, false); e.wait(); }
    { Enc e; A::encode_sparse_verify(e, st, L, qn, ckv_chunk, sinks, out_lc, vpos, nver, true); e.wait(); }
    snprintf(msg, sizeof msg, "verify fused combine h%d_n (n=%d) bit-identical to split combine", hg, nver);
    check(memcmp(out_ref.cpu(), out_lc.cpu(), (size_t)nver * 64 * 512 * 4) == 0, msg);
  }
}

static void test_index_decode() {
  printf("indexer decode scoring + top-k (full scan, candidate blocks, list mode) vs CPU reference\n");
  A::Options o; o.max_pos = 65536; o.max_chunk = 16;
  A::State st; A::init(st, o);
  auto& d = Device::get();
  Rng r(5);
  // source 20 (ratio 1) keys: fp4-simulated random vectors
  const int pos = 40000, len = pos + 1;
  uint16_t* ik = (uint16_t*)st.ikey[3].cpu();
  std::vector<float> keys((size_t)len * 128);
  for (int t = 0; t < len; t++) {
    float k[128];
    for (int i = 0; i < 128; i++) k[i] = r.normal(1);
    R::fp4_sim_e8m0(k, 128);
    for (int i = 0; i < 128; i++) { ik[(size_t)t * 128 + i] = R::f32_to_f16(k[i]); keys[(size_t)t * 128 + i] = k[i]; }
  }
  Buffer iq = d.alloc(32 * 128 * 4), iw = d.alloc(32 * 4);
  float* qp = (float*)iq.cpu();
  for (int i = 0; i < 4096; i++) qp[i] = r.normal(1);
  for (int i = 0; i < 32; i++) ((float*)iw.cpu())[i] = r.normal(1);
  auto tab = R::rope_table(o.max_pos, true);
  float qq[4096], ww[32];
  R::index_q(qp, (float*)iw.cpu(), &tab[(size_t)pos * 64], true, qq, ww);
  std::vector<float> sc;
  R::index_scores(qq, ww, keys.data(), len, sc);
  // layer 20: candidate source
  { Enc e; A::encode_index_decode(e, st, 20, iq, iw, pos); e.wait(); }
  ErrStat es; es.add((float*)st.dec_scores.cpu(), sc.data(), len);
  char msg[160];
  snprintf(msg, sizeof msg, "layer 20 scores: rel_max %.2e", es.rel_max());
  check(es.rel_max() < 1e-5, msg);
  auto ref_top = R::topk_sorted(sc, 512);
  std::vector<int> g((int*)st.topk.cpu(), (int*)st.topk.cpu() + 512);
  check(g == ref_top, "layer 20 top-512 == reference");
  auto ref_cand = R::candidate_blocks(sc, len);
  std::vector<int> gc((int*)st.cand_list.cpu(), (int*)st.cand_list.cpu() + 2048);
  check(gc == ref_cand, "layer 20 candidate blocks == reference (2048, newest pinned)");
  // layer 24: candidate user, list mode
  for (int i = 0; i < 4096; i++) qp[i] = r.normal(1);
  R::index_q(qp, (float*)iw.cpu(), &tab[(size_t)pos * 64], true, qq, ww);
  R::index_scores(qq, ww, keys.data(), len, sc);
  std::vector<char> keep(len, 0);
  for (int b : ref_cand) for (int i = b * 8; i < std::min(len, b * 8 + 8); i++) keep[i] = 1;
  for (int i = 0; i < len; i++) if (!keep[i]) sc[i] = -INFINITY;
  { Enc e; A::encode_index_decode(e, st, 24, iq, iw, pos); e.wait(); }
  ref_top = R::topk_sorted(sc, 512);
  g.assign((int*)st.topk.cpu(), (int*)st.topk.cpu() + 512);
  check(g == ref_top, "layer 24 (candidate-restricted) top-512 == reference");
  // small len (< 512 visible)
  { Enc e; A::encode_index_decode(e, st, 20, iq, iw, 100); e.wait(); }
  g.assign((int*)st.topk.cpu(), (int*)st.topk.cpu() + 512);
  bool ok = true;
  for (int i = 0; i < 512; i++) ok &= g[i] == (i <= 100 ? i : -1);
  check(ok, "pos=100: all 101 visible rows selected, rest -1");
}

// Verify path must reproduce token 0 of a batched sparse-attention verification exactly like n=1 decode.
static void test_sparse_verify_vs_decode() {
  auto& d = Device::get();
  Rng r(29);
  for (int L : {0, 3, 20, 24}) {
    A::Options o; o.max_pos = 8192; o.max_chunk = 64;
    o.dec_sparse_packed = A::Options::from_env().dec_sparse_packed;
    A::State st; A::init(st, o);
    uint16_t* ring = (uint16_t*)st.win[L].cpu();
    for (int i = 0; i < 128 * 512; i++) ring[i] = R::f32_to_f16(r.normal(1));
    const int rk = (A::ratio_of(L) > 0) ? A::src_slot(A::kv_source_of(L)) : 0;
    uint16_t* ckv = (uint16_t*)st.ckv[rk].cpu();
    const int crow = 3000;
    for (int i = 0; i < crow * 512; i++) ckv[i] = R::f32_to_f16(r.normal(1));
    const int nver = 4, start = 1000;
    Buffer q = d.alloc((size_t)nver * 64 * 512 * 4), sinks = d.alloc(64 * 4);
    Buffer out_dec = d.alloc(64 * 512 * 4), out_ver = d.alloc((size_t)nver * 64 * 512 * 4);
    for (int i = 0; i < nver * 64 * 512; i++) ((float*)q.cpu())[i] = r.normal(0.1f);
    for (int i = 0; i < 64; i++) ((float*)sinks.cpu())[i] = r.normal(1);
    int* tk = (int*)st.topk.cpu();
    for (int t = 0; t < nver; t++) for (int i = 0; i < 512; i++) tk[t * 512 + i] = (int)r.uni(0, crow - 1);
    Buffer ck = d.alloc((size_t)nver * 512 * 2);
    uint16_t* ckp = (uint16_t*)ck.cpu();
    for (int i = 0; i < nver * 512; i++) ckp[i] = R::f32_to_f16(r.normal(1));
    // Decode path writes the current token's KV into the ring before attention.
    memcpy(ring + (size_t)(start % 128) * 512, ckp, 512 * 2);
    { Enc e; A::encode_sparse(e, st, L, q, sinks, out_dec, start, 1, false); e.wait(); }
    { Enc e; A::encode_sparse_verify(e, st, L, q, ck, sinks, out_ver, start, nver, false); e.wait(); }
    const bool ok = memcmp(out_dec.cpu(), out_ver.cpu(), 64 * 512 * 4) == 0;
    printf("verify sparse L=%d n=%d token0 vs decode n=1 bit-identical: %s\n", L, nver, ok ? "ok" : "FAIL");
    check(ok, "verify sparse token0 vs decode");
    // Default model path: split-K with the fused combine (batch 3D dispatch when n >= 2).
    { Enc e; A::encode_sparse(e, st, L, q, sinks, out_dec, start, 1, true); e.wait(); }
    { Enc e; A::encode_sparse_verify(e, st, L, q, ck, sinks, out_ver, start, nver, true); e.wait(); }
    const bool okf = memcmp(out_dec.cpu(), out_ver.cpu(), 64 * 512 * 4) == 0;
    printf("verify sparse L=%d n=%d fused-combine token0 vs decode n=1 bit-identical: %s\n", L, nver,
           okf ? "ok" : "FAIL");
    check(okf, "verify sparse token0 vs decode (fused combine)");
    for (Buffer* b : {&q, &sinks, &out_dec, &out_ver, &ck}) d.release(*b);
  }
}

// Packed 8-row staged SRAM sparse attention (MACSEEK_ATTN_DEC_PACKED=1) must be 0-ULP bit-identical to the 16-row
// baseline schedule for decode (split-K / fused combine) and batched verify (lc / lc_n) across mixed half-chunks.
static void test_sparse_packed_bit_exact() {
  printf("packed 8-row SRAM sparse attention 0-ULP parity vs 16-row baseline\n");
  auto& d = Device::get();
  Rng r(43);
  const int nver = 4, start = 1000, crow = 3000;
  for (int L : {0, 3, 20}) {
    A::Options o; o.max_pos = 8192; o.max_chunk = 64;
    o.dec_heads_tg = 8;
    A::State st; A::init(st, o);
    uint16_t* ring = (uint16_t*)st.win[L].cpu();
    for (int i = 0; i < 128 * 512; i++) ring[i] = R::f32_to_f16(r.normal(1));
    const int ntop = A::ratio_of(L) > 0 ? A::kTopk : 0;
    if (ntop > 0) {
      const int rk = A::src_slot(A::kv_source_of(L));
      uint16_t* ckv = (uint16_t*)st.ckv[rk].cpu();
      for (int i = 0; i < crow * 512; i++) ckv[i] = R::f32_to_f16(r.normal(1));
      int* tk = (int*)st.topk.cpu();
      for (int t = 0; t < nver; t++) {
        for (int i = 0; i < ntop; i++) {
          const int chunk = i / 16, in_chunk = i % 16;
          int id = (int)r.uni(0, crow - 1);
          // Mix full chunks with rt=0-only, rt=1-only, empty, and single-row partial halves.
          if ((chunk + t) % 5 == 0) id = -1;
          else if ((chunk + t) % 5 == 1 && in_chunk >= 8) id = -1;
          else if ((chunk + t) % 5 == 2 && in_chunk < 8) id = -1;
          else if ((chunk + t) % 7 == 6 && in_chunk != 3 && in_chunk != 11) id = -1;
          tk[(size_t)t * ntop + i] = id;
        }
      }
    }
    Buffer q = d.alloc((size_t)nver * 64 * 512 * 4), sinks = d.alloc(64 * 4);
    Buffer out_base = d.alloc(64 * 512 * 4), out_pack = d.alloc(64 * 512 * 4);
    Buffer out_base_n = d.alloc((size_t)nver * 64 * 512 * 4), out_pack_n = d.alloc((size_t)nver * 64 * 512 * 4);
    Buffer ck = d.alloc((size_t)nver * 512 * 2);
    for (int i = 0; i < nver * 64 * 512; i++) ((float*)q.cpu())[i] = r.normal(0.1f);
    for (int i = 0; i < 64; i++) ((float*)sinks.cpu())[i] = r.normal(1);
    uint16_t* ckp = (uint16_t*)ck.cpu();
    for (int i = 0; i < nver * 512; i++) ckp[i] = R::f32_to_f16(r.normal(1));
    memcpy(ring + (size_t)(start % 128) * 512, ckp, 512 * 2);  // decode path writes the current token KV into the ring
    for (int rps : {64, 32}) {
      st.opt.dec_rows_split = rps;
      for (int fused = 0; fused <= 1; fused++) {
        const bool fc = fused != 0;
        st.opt.dec_sparse_packed = false;
        { Enc e; A::encode_sparse(e, st, L, q, sinks, out_base, start, 1, fc); e.wait(); }
        st.opt.dec_sparse_packed = true;
        { Enc e; A::encode_sparse(e, st, L, q, sinks, out_pack, start, 1, fc); e.wait(); }
        char msg[160];
        snprintf(msg, sizeof msg, "decode L=%d rps=%d fused=%d: packed bit-identical to baseline", L, rps, fused);
        check(memcmp(out_base.cpu(), out_pack.cpu(), 64 * 512 * 4) == 0, msg);

        st.opt.dec_sparse_packed = false;
        { Enc e; A::encode_sparse_verify(e, st, L, q, ck, sinks, out_base_n, start, nver, fc); e.wait(); }
        st.opt.dec_sparse_packed = true;
        { Enc e; A::encode_sparse_verify(e, st, L, q, ck, sinks, out_pack_n, start, nver, fc); e.wait(); }
        snprintf(msg, sizeof msg, "verify L=%d rps=%d fused=%d: packed bit-identical to baseline", L, rps, fused);
        check(memcmp(out_base_n.cpu(), out_pack_n.cpu(), (size_t)nver * 64 * 512 * 4) == 0, msg);
      }
    }
    for (Buffer* b : {&q, &sinks, &out_base, &out_pack, &out_base_n, &out_pack_n, &ck}) d.release(*b);
  }
}

static void test_index_verify_vs_decode() {
  A::Options o; o.max_pos = 65536; o.max_chunk = 16;
  A::State st; A::init(st, o);
  auto& d = Device::get();
  Rng r(31);
  const int pos = 40000, len = pos + 1, nver = 4, start = pos - (nver - 1);
  uint16_t* ik = (uint16_t*)st.ikey[3].cpu();
  for (int t = 0; t < len; t++) {
    float k[128];
    for (int i = 0; i < 128; i++) k[i] = r.normal(1);
    R::fp4_sim_e8m0(k, 128);
    for (int i = 0; i < 128; i++) ik[(size_t)t * 128 + i] = R::f32_to_f16(k[i]);
  }
  Buffer iq = d.alloc((size_t)nver * 32 * 128 * 4), iw = d.alloc((size_t)nver * 32 * 4);
  for (int i = 0; i < nver * 32 * 128; i++) ((float*)iq.cpu())[i] = r.normal(1);
  for (int i = 0; i < nver * 32; i++) ((float*)iw.cpu())[i] = r.normal(1);
  { Enc e; A::encode_index_verify(e, st, 20, iq, iw, start, nver); e.wait(); }
  std::vector<int> vtop((int*)st.topk.cpu(), (int*)st.topk.cpu() + 512);
  { Enc e; A::encode_index_decode(e, st, 20, iq, iw, start); e.wait(); }
  std::vector<int> dtop((int*)st.topk.cpu(), (int*)st.topk.cpu() + 512);
  const bool ok = vtop == dtop;
  printf("verify index n=%d token0 vs decode n=1 topk bit-identical: %s\n", nver, ok ? "ok" : "FAIL");
  check(ok, "verify index token0 vs decode");
  // Candidate-list layer 24 uses the candidate list produced by source layer 20.
  { Enc e; A::encode_index_verify(e, st, 20, iq, iw, start, nver); e.wait(); }
  { Enc e; A::encode_index_verify(e, st, 24, iq, iw, start, nver); e.wait(); }
  std::vector<int> v24((int*)st.topk.cpu(), (int*)st.topk.cpu() + 512);
  { Enc e; A::encode_index_decode(e, st, 20, iq, iw, start); e.wait(); }
  { Enc e; A::encode_index_decode(e, st, 24, iq, iw, start); e.wait(); }
  std::vector<int> d24((int*)st.topk.cpu(), (int*)st.topk.cpu() + 512);
  const bool ok24 = v24 == d24;
  printf("verify index layer24 candidate-list n=%d token0 vs decode topk bit-identical: %s\n", nver,
         ok24 ? "ok" : "FAIL");
  check(ok24, "verify index layer24 token0 vs decode");
}

static void test_compress_verify_vs_decode() {
  auto& d = Device::get();
  Rng r(37);
  for (int L : {2, 20}) {
    for (int start : {1000, 1001}) {
      A::Options o; o.max_pos = 8192; o.max_chunk = 64;
      A::State sa, sb; A::init(sa, o); A::init(sb, o);
      const int n = 4, sl = A::src_slot(A::kv_source_of(L));
      Buffer ck = d.alloc((size_t)n * 512 * 4), cg = d.alloc((size_t)n * 512 * 4);
      Buffer cn = d.alloc(512 * 4), iw = d.alloc(128 * 512 * 2), ik = d.alloc(128 * 4);
      for (int i = 0; i < n * 512; i++) ((float*)ck.cpu())[i] = r.normal(0.5f);
      for (int i = 0; i < n * 512; i++) ((float*)cg.cpu())[i] = r.normal(0.5f);
      for (int i = 0; i < 512; i++) ((float*)cn.cpu())[i] = 1.0f + 0.2f * r.normal(1);
      memset(iw.cpu(), 0, 128 * 512 * 2);
      for (int i = 0; i < 128; i++) ((float*)ik.cpu())[i] = 1.0f + 0.2f * r.normal(1);
      A::LayerIO io; io.layer = L; io.c_kv = ck; io.c_gate = cg; io.c_norm = cn; io.idx_wk = iw; io.idx_knorm = ik;
      { Enc e; A::encode_compress(e, sa, L, io, start, n, false); e.wait(); }
      for (int t = 0; t < n; t++) {
        A::LayerIO iot = io;
        iot.c_kv = ck.sub((size_t)t * 512 * 4, 512 * 4);
        iot.c_gate = cg.sub((size_t)t * 512 * 4, 512 * 4);
        Enc e; A::encode_compress(e, sb, L, iot, start + t, 1, false); e.wait();
      }
      const bool okc = memcmp(sa.ckv[sl].cpu(), sb.ckv[sl].cpu(), sa.ckv[sl].size) == 0;
      const bool oki = memcmp(sa.ikey[sl].cpu(), sb.ikey[sl].cpu(), sa.ikey[sl].size) == 0;
      // cst holds only the trailing partial group. When the batch ends exactly at a group boundary there is no live
      // partial state; the group kernel leaves stale bytes in the unused slots, which the next pending token
      // overwrites before any full group can read them. Only compare cst when a partial group is live.
      const int ratio = A::ratio_of(L);
      const bool live_cst = ratio > 1 && (start + n) % ratio != 0;
      const bool oks = !live_cst || memcmp(sa.cst[sl].cpu(), sb.cst[sl].cpu(), sa.cst[sl].size) == 0;
      const bool ok = okc && oki && oks;
      auto first_diff = [](const Buffer& a, const Buffer& b) -> long {
        const uint8_t* pa = (const uint8_t*)a.cpu(), *pb = (const uint8_t*)b.cpu();
        for (size_t i = 0; i < a.size; i++) if (pa[i] != pb[i]) return (long)i;
        return -1;
      };
      if (!ok)
        printf("    ckv=%s (first byte %ld) ikey=%s (first byte %ld) cst=%s (first byte %ld)\n",
               okc ? "ok" : "DIFF", first_diff(sa.ckv[sl], sb.ckv[sl]), oki ? "ok" : "DIFF",
               first_diff(sa.ikey[sl], sb.ikey[sl]), oks ? "ok" : "DIFF", first_diff(sa.cst[sl], sb.cst[sl]));
      printf("verify compress L=%d start=%d n=%d vs sequential bit-identical: %s\n", L, start, n, ok ? "ok" : "FAIL");
      check(ok, "verify compress batch vs sequential");
      for (Buffer* b : {&ck, &cg, &cn, &iw, &ik}) d.release(*b);
    }
  }
}

int main() {
  test_quant();
  test_topk();
  test_index_decode();
  test_sparse();
  test_sparse_verify_vs_decode();
  test_sparse_packed_bit_exact();
  test_index_verify_vs_decode();
  test_compress_verify_vs_decode();
  printf(g_fail ? "FAILED (%d)\n" : "all passed\n", g_fail);
  return g_fail ? 1 : 0;
}
