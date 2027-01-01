// encode_moe_decode vs CPU reference: 6 routed experts (+ shared) in one arena buffer at unaligned (4-byte) offsets,
// all type combinations used by the model, clamp paths exercised with a large-x case.
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>
#include "quant_test_util.hpp"

using namespace qt;
using ms::q::QType;
namespace mq = ms::q;

struct Case { QType gu, down, sh; int n_routed; bool shared; float xscale; };

static double silu_clamped(double g, double u, double w) {
  g = std::min(g, 10.0);
  u = std::max(-10.0, std::min(10.0, u));
  return g / (1.0 + std::exp(-g)) * u * w;
}

int main() {
  const int D = mq::kExpertDim, I = mq::kExpertInter;
  const Case cases[] = {
      {QType::IQ1_S, QType::IQ1_S, QType::Q6_K, 6, true, 1.f},
      {QType::IQ1_S, QType::IQ2_XXS, QType::Q8_0, 6, true, 1.f},
      {QType::IQ1_S, QType::IQ2_XXS, QType::Q6_K, 6, true, 1.f},
      {QType::IQ2_XXS, QType::IQ2_XXS, QType::Q6_K, 6, true, 1.f},
      {QType::IQ1_M, QType::IQ1_M, QType::Q5_K, 6, true, 1.f},
      {QType::IQ2_XXS, QType::IQ1_M, QType::Q5_K, 6, true, 1.f},
      {QType::IQ2_XS, QType::IQ2_XS, QType::Q5_K, 6, true, 1.f},
      {QType::IQ2_XS, QType::IQ2_XXS, QType::Q5_K, 6, true, 1.f},
      {QType::IQ2_XXS, QType::IQ2_S, QType::Q8_0, 6, true, 1.f},
      {QType::IQ2_S, QType::IQ2_S, QType::Q5_K, 6, true, 1.f},
      {QType::IQ3_XXS, QType::IQ3_XXS, QType::Q8_0, 6, true, 1.f},
      {QType::IQ3_S, QType::IQ3_S, QType::Q8_0, 6, true, 1.f},
      {QType::Q1_0, QType::Q1_0, QType::Q5_K, 6, true, 1.f},
      {QType::MXFP4, QType::MXFP4, QType::BF16, 6, true, 1.f},
      {QType::Q2_K, QType::Q2_K, QType::Q5_K, 6, true, 1.f},
      {QType::Q3_K, QType::Q3_K, QType::Q5_K, 6, true, 1.f},
      {QType::Q2_K, QType::Q3_K, QType::Q5_K, 6, true, 1.f},
      {QType::Q3_K, QType::Q2_K, QType::Q5_K, 6, true, 1.f},
      {QType::Q2_K, QType::Q4_K, QType::Q5_K, 6, true, 1.f},
      {QType::Q4_K, QType::Q4_K, QType::Q5_K, 6, true, 1.f},
      {QType::MXFP4, QType::MXFP4, QType::Q8_0, 6, true, 1.f},
      {QType::Q3_K, QType::MXFP4, QType::Q8_0, 6, true, 1.f},
      {QType::IQ2_XXS, QType::IQ2_XXS, QType::Q8_0, 3, false, 1.f},
      {QType::IQ1_S, QType::IQ1_S, QType::Q6_K, 0, true, 1.f},
      {QType::IQ1_S, QType::IQ1_S, QType::Q6_K, 6, true, 40.f},  // drives gate/up past the +-10 clamps
  };
  int fails = 0;
  auto& dev = ms::Device::get();
  for (const Case& c : cases) {
    const int n_exp = c.n_routed + (c.shared ? 1 : 0);
    std::vector<std::vector<uint8_t>> G(n_exp), U(n_exp), Dn(n_exp);
    std::vector<QType> tgu(n_exp), td(n_exp);
    size_t total = 0;
    for (int e = 0; e < n_exp; e++) {
      bool sh = e == c.n_routed;
      tgu[e] = sh ? c.sh : c.gu; td[e] = sh ? c.sh : c.down;
      G[e] = ref::random_blocks(tgu[e], (int64_t)I * D, 100 + e * 3);
      U[e] = ref::random_blocks(tgu[e], (int64_t)I * D, 101 + e * 3);
      Dn[e] = ref::random_blocks(td[e], (int64_t)I * D, 102 + e * 3);
      total += G[e].size() + U[e].size() + Dn[e].size() + 3 * 20;
    }
    // arena with 4-byte-aligned (not 16) offsets, in a shuffled order
    Buffer arena = dev.alloc(total + 64, "arena");
    mq::MoeDecodeArgs a;
    a.t_gate_up = c.gu; a.t_down = c.down; a.t_shared = c.sh; a.n_routed = c.n_routed; a.has_shared = c.shared;
    size_t off = 4;
    auto place = [&](const std::vector<uint8_t>& v) {
      memcpy((uint8_t*)arena.cpu() + off, v.data(), v.size());
      Buffer b = arena.sub(off, v.size());
      off += v.size() + 12;
      return b;
    };
    for (int e = n_exp - 1; e >= 0; e--) {
      mq::ExpertSlot s;
      s.down = place(Dn[e]); s.gate = place(G[e]); s.up = place(U[e]);
      if (e == c.n_routed) a.shared = s; else a.slot[e] = s;
    }
    auto x = randvec(D, 77, c.xscale);
    auto y0 = randvec(D, 78);
    std::vector<float> w = {0.31f, 0.22f, 0.17f, 0.12f, 0.1f, 0.08f};
    Buffer bx = upload(x.data(), D * 4), by = upload(y0.data(), D * 4), bw = upload(w.data(), w.size() * 4);
    Buffer scratch = dev.alloc(mq::moe_decode_scratch_bytes());
    a.weights = bw; a.x = bx; a.y = by; a.scratch = scratch;
    { ms::Enc enc; mq::encode_moe_decode(enc, a); enc.wait(); }

    // reference
    std::vector<double> yref(y0.begin(), y0.end()), ymag(D);
    for (int i = 0; i < D; i++) ymag[i] = std::fabs(y0[i]);
    int clamped = 0;
    double h_err = 0;
    const float* hgpu = (const float*)scratch.cpu();
    for (int e = 0; e < n_exp; e++) {
      std::vector<double> g, gm, u, um;
      ref_matvec(tgu[e], G[e].data(), I, D, x.data(), g, gm);
      ref_matvec(tgu[e], U[e].data(), I, D, x.data(), u, um);
      const double we = e == c.n_routed ? 1.0 : w[e];
      std::vector<float> h(I);
      for (int r = 0; r < I; r++) {
        h[r] = (float)silu_clamped(g[r], u[r], we);
        if (g[r] > 10 || std::fabs(u[r]) > 10) clamped++;
        double sc = std::fabs(we) * (gm[r] + um[r]) * 12 + 1e-6;  // |dh| <~ (|dg|+|du|) * max slope
        h_err = std::max(h_err, std::fabs(hgpu[e * I + r] - h[r]) / sc);
      }
      std::vector<double> yd, ydm;
      ref_matvec(td[e], Dn[e].data(), D, I, h.data(), yd, ydm);
      for (int i = 0; i < D; i++) { yref[i] += yd[i]; ymag[i] += ydm[i]; }
    }
    double err = max_norm_err((float*)by.cpu(), yref, ymag, D);
    bool ok = err <= 5e-5 && h_err <= 2e-5;
    printf("  gu=%-7s down=%-7s shared=%-4s routed=%d  clamped=%5d  h_err %.2e  y_err %.2e  %s\n",
           mq::type_name(c.gu), mq::type_name(c.down), c.shared ? mq::type_name(c.sh) : "-", c.n_routed, clamped,
           h_err, err, ok ? "ok" : "FAIL");
    fails += !ok;
    dev.release(arena); dev.release(bx); dev.release(by); dev.release(bw); dev.release(scratch);
  }
  // Bitwise check: verify_step exact-N kernels vs n sequential single-token calls (memcmp == 0!)
  {
    const int N = 4;
    auto fill_r = [](std::vector<float>& v, uint64_t seed) {
      for (size_t i = 0; i < v.size(); i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        v[i] = ((float)(int32_t)(seed >> 33) / 1073741824.f) * 0.5f;
      }
    };
    for (mq::QType qt : {mq::QType::Q6_K, mq::QType::Q5_K, mq::QType::Q4_K, mq::QType::Q3_K, mq::QType::Q2_K,
                         mq::QType::Q8_0, mq::QType::MXFP4, mq::QType::BF16, mq::QType::F16, mq::QType::F32}) {
      const int R = 512, C = 1280;
      auto W = ref::random_blocks(qt, (int64_t)R * C, 99);
      std::vector<float> X(N * C); fill_r(X, 101);
      ms::Buffer bW = dev.alloc(W.size()), bX = dev.alloc(X.size() * 4);
      ms::Buffer bY1 = dev.alloc((size_t)N * R * 4), bYn = dev.alloc((size_t)N * R * 4);
      memcpy(bW.cpu(), W.data(), W.size()); memcpy(bX.cpu(), X.data(), X.size() * 4);
      {
        ms::Enc e;
        for (int t = 0; t < N; t++)
          mq::encode_matvec(e, qt, bW, R, C, bX.sub((size_t)t * C * 4, (size_t)C * 4), bY1.sub((size_t)t * R * 4, (size_t)R * 4));
        mq::encode_matvec_exact_n(e, qt, bW, R, C, bX, bYn, N);
        e.wait();
      }
      int diff = 0;
      const uint32_t* u1 = (const uint32_t*)bY1.cpu(), *un = (const uint32_t*)bYn.cpu();
      int maxu = 0; float maxd = 0; const float *f1 = (const float*)bY1.cpu(), *fn = (const float*)bYn.cpu();
      for (int i = 0; i < N * R; i++) if (u1[i] != un[i]) { diff++; maxu = std::max(maxu, std::abs((int)u1[i] - (int)un[i])); maxd = std::max(maxd, std::fabs(f1[i] - fn[i])); }
      printf("  bitwise q_mv_b %-5s (n=%d): %d/%d differ max_ulp=%d max_abs=%.2e %s\n", mq::type_name(qt), N, diff, N * R, maxu, maxd, diff ? "DIFF" : "BIT-EXACT");
      dev.release(bW); dev.release(bX); dev.release(bY1); dev.release(bYn);
    }
    // Real attention shapes with block-diagonal groups (o_a: 8192x4096, groups=8) and a large-row matrix (q_b).
    struct GroupCase { mq::QType t; int rows, cols, groups; };
    const GroupCase gcases[] = {
        {mq::QType::Q6_K, 8192, 4096, 8}, {mq::QType::Q5_K, 8192, 4096, 8},
        {mq::QType::Q6_K, 32768, 1280, 1}, {mq::QType::Q5_K, 32768, 1280, 1},
        {mq::QType::Q8_0, 1280, 5120, 1}, {mq::QType::Q8_0, 512, 5120, 1},
        {mq::QType::Q5_K, 5120, 8192, 1}, {mq::QType::Q5_K, 25600, 6144, 1},
        {mq::QType::Q5_K, 129280, 5120, 1}};
    for (const auto& c : gcases) {
      auto W = ref::random_blocks(c.t, (int64_t)c.rows * c.cols, 77);
      const size_t xs = (size_t)c.cols * c.groups;
      std::vector<float> X((size_t)N * xs); fill_r(X, 78);
      ms::Buffer bW = dev.alloc(W.size()), bX = dev.alloc(X.size() * 4);
      ms::Buffer bY1 = dev.alloc((size_t)N * c.rows * 4), bYn = dev.alloc((size_t)N * c.rows * 4);
      memcpy(bW.cpu(), W.data(), W.size()); memcpy(bX.cpu(), X.data(), X.size() * 4);
      {
        ms::Enc e;
        for (int t = 0; t < N; t++)
          mq::encode_matvec(e, c.t, bW, c.rows, c.cols, bX.sub((size_t)t * xs * 4, xs * 4),
                            bY1.sub((size_t)t * c.rows * 4, (size_t)c.rows * 4), false, c.groups);
        mq::encode_matvec_exact_n(e, c.t, bW, c.rows, c.cols, bX, bYn, N, false, c.groups);
        e.wait();
      }
      int diff = 0;
      const uint32_t* u1 = (const uint32_t*)bY1.cpu(), *un = (const uint32_t*)bYn.cpu();
      for (int i = 0; i < N * c.rows; i++) diff += u1[i] != un[i];
      printf("  bitwise q_mv_b grouped %-5s [%d x %d g%d] (n=%d): %d/%d differ %s\n", mq::type_name(c.t), c.rows, c.cols,
             c.groups, N, diff, N * c.rows, diff ? "DIFF" : "BIT-EXACT");
      dev.release(bW); dev.release(bX); dev.release(bY1); dev.release(bYn);
    }
    // Shared MoE verify
    for (mq::QType qt : {mq::QType::Q6_K, mq::QType::Q5_K, mq::QType::Q8_0}) {
      auto G = ref::random_blocks(qt, (int64_t)I * D, 111);
      auto U = ref::random_blocks(qt, (int64_t)I * D, 112);
      auto Dn = ref::random_blocks(qt, (int64_t)D * I, 113);
      std::vector<float> X(N * D); fill_r(X, 114);
      ms::Buffer bG = dev.alloc(G.size()), bU = dev.alloc(U.size()), bDn = dev.alloc(Dn.size());
      ms::Buffer bX = dev.alloc(X.size() * 4), bY1 = dev.alloc((size_t)N * D * 4), bYn = dev.alloc((size_t)N * D * 4);
      ms::Buffer scr1 = dev.alloc(mq::moe_decode_scratch_bytes()), scrn = dev.alloc(mq::moe_verify_scratch_bytes(N));
      ms::Buffer dummy = dev.alloc(256);
      memcpy(bG.cpu(), G.data(), G.size()); memcpy(bU.cpu(), U.data(), U.size()); memcpy(bDn.cpu(), Dn.data(), Dn.size());
      memcpy(bX.cpu(), X.data(), X.size() * 4);
      {
        ms::Enc e;
        for (int t = 0; t < N; t++) {
          mq::MoeDecodeArgs a; a.t_shared = qt; a.n_routed = 6; a.has_shared = true; a.overwrite_shared = true;
          a.shared = {bG, bU, bDn}; a.x = bX.sub((size_t)t * D * 4, (size_t)D * 4);
          a.y = bY1.sub((size_t)t * D * 4, (size_t)D * 4); a.scratch = scr1;
          mq::encode_moe_decode_table_part(e, a, dummy, mq::MoePart::Shared);
          e.barrier();
        }
        mq::MoeDecodeArgs an; an.t_shared = qt; an.n_routed = 6; an.has_shared = true; an.overwrite_shared = true;
        an.shared = {bG, bU, bDn}; an.x = bX; an.y = bYn; an.scratch = scrn;
        mq::encode_moe_verify_shared(e, an, N, true, true);
        e.wait();
      }
      int diff = 0;
      const uint32_t* u1 = (const uint32_t*)bY1.cpu(), *un = (const uint32_t*)bYn.cpu();
      for (int i = 0; i < N * D; i++) if (u1[i] != un[i]) diff++;
      printf("  bitwise moe_shared %-5s (n=%d): %d/%d differ %s\n", mq::type_name(qt), N, diff, N * D, diff ? "DIFF" : "BIT-EXACT");
      dev.release(bG); dev.release(bU); dev.release(bDn); dev.release(bX); dev.release(bY1); dev.release(bYn);
      dev.release(scr1); dev.release(scrn); dev.release(dummy);
    }
    // Routed MoE verify (with shared expert ids across tokens!)
    // Exercise N=4 (MT=4 path), N=5 (um8 dispatch threshold with nu 2..4 experts only), and N=8
    // (nu in 5..8 MT=8 bucket + nu in 1..4 MT=4 buckets) under MACSEEK_MOE_GU_UM8=1 and =0.
    std::optional<std::string> prev_um8;
    if (const char* cur = std::getenv("MACSEEK_MOE_GU_UM8")) prev_um8 = std::string(cur);
    for (int Nv : {4, 5, 8}) {
      for (int um8_mode : {1, 0}) {
        setenv("MACSEEK_MOE_GU_UM8", um8_mode ? "1" : "0", 1);
        for (mq::QType qt : {mq::QType::IQ1_S, mq::QType::IQ1_M, mq::QType::IQ2_XXS, mq::QType::IQ2_XS, mq::QType::IQ2_S,
                             mq::QType::IQ3_XXS, mq::QType::IQ3_S, mq::QType::Q1_0, mq::QType::Q2_K, mq::QType::Q3_K,
                             mq::QType::Q4_K, mq::QType::MXFP4}) {
          const int NU = (Nv >= 5) ? 12 : 9;
          std::vector<std::vector<uint8_t>> G(NU), U(NU), Dn(NU);
          size_t gsz = mq::row_bytes(qt, D) * (size_t)I, dsz = mq::row_bytes(qt, I) * (size_t)D;
          ms::Buffer arena = dev.alloc((size_t)NU * (gsz * 2 + dsz) + 65536);
          uint64_t gbase = [(__bridge id<MTLBuffer>)arena.buf gpuAddress];
          size_t off = 0;
          std::vector<uint64_t> gp(NU), up(NU), dp(NU);
          for (int u = 0; u < NU; u++) {
            G[u] = ref::random_blocks(qt, (int64_t)I * D, 200 + u * 3);
            U[u] = ref::random_blocks(qt, (int64_t)I * D, 201 + u * 3);
            Dn[u] = ref::random_blocks(qt, (int64_t)D * I, 202 + u * 3);
            memcpy((char*)arena.cpu() + off, G[u].data(), gsz); gp[u] = gbase + off; off = (off + gsz + 255) & ~255ull;
            memcpy((char*)arena.cpu() + off, U[u].data(), gsz); up[u] = gbase + off; off = (off + gsz + 255) & ~255ull;
            memcpy((char*)arena.cpu() + off, Dn[u].data(), dsz); dp[u] = gbase + off; off = (off + dsz + 255) & ~255ull;
          }
          std::vector<float> X(Nv * D), W(Nv * 6);
          fill_r(X, 301); fill_r(W, 302);
          ms::Buffer bX = dev.alloc(X.size() * 4), bW = dev.alloc(W.size() * 4);
          ms::Buffer bY1 = dev.alloc((size_t)Nv * D * 4), bYn = dev.alloc((size_t)Nv * D * 4);
          ms::Buffer scr1 = dev.alloc(mq::moe_decode_scratch_bytes()), scrn = dev.alloc(mq::moe_verify_scratch_bytes(Nv));
          ms::Buffer ptbl = dev.alloc((size_t)Nv * 6 * 24), utbl = dev.alloc(8192), indb = dev.alloc(64);
          memcpy(bX.cpu(), X.data(), X.size() * 4); memcpy(bW.cpu(), W.data(), W.size() * 4);
          uint64_t* pt = (uint64_t*)ptbl.cpu();
          mq::UniqueGuDesc tmp_u[48];
          for (int u = 0; u < NU; u++) { tmp_u[u].g = gp[u]; tmp_u[u].u = up[u]; tmp_u[u].n_uses = 0; tmp_u[u].pad = 0; }
          for (int t = 0; t < Nv; t++) for (int k = 0; k < 6; k++) {
            int u = 0;
            if (Nv == 8) {
              // Deterministic 6-distinct-expert-per-token routing covering nu in {1, 2, 3, 4, 5, 6, 7, 8}
              if (k == 0) u = 0;                       // nu = 8
              else if (k == 1) u = (t < 7) ? 1 : 9;    // u=1: nu=7, u=9: nu=1
              else if (k == 2) u = (t < 6) ? 2 : 10;   // u=2: nu=6, u=10: nu=2
              else if (k == 3) u = (t < 5) ? 3 : 11;   // u=3: nu=5, u=11: nu=3
              else if (k == 4) u = 4 + (t % 2);        // u=4,5: nu=4
              else u = 6 + (t % 3);                    // u=6,7: nu=3, u=8: nu=2
            } else {
              u = (t + k) % NU;
            }
            int i = t * 6 + k;
            pt[i * 3 + 0] = gp[u]; pt[i * 3 + 1] = up[u]; pt[i * 3 + 2] = dp[u];
            tmp_u[u].tk[tmp_u[u].n_uses++] = (uint32_t)((t << 4) | k);
          }
          auto* ut1 = (mq::UniqueGuDesc*)utbl.cpu();
          auto* utM = ut1 + 48; auto* ut2 = ut1 + 72; auto* ut3 = ut1 + 96; auto* ut5 = ut1 + 112;
          uint32_t nu1 = 0, nuM = 0, nu2 = 0, nu3 = 0, nu5 = 0;
          for (int u = 0; u < NU; u++) {
            if (tmp_u[u].n_uses == 1u) ut1[nu1++] = tmp_u[u];
            else if (tmp_u[u].n_uses >= 2u) {
              utM[nuM++] = tmp_u[u];
              if (tmp_u[u].n_uses == 2u) ut2[nu2++] = tmp_u[u];
              else ut3[nu3++] = tmp_u[u];
              if (tmp_u[u].n_uses >= 5u) ut5[nu5++] = tmp_u[u];
            }
          }
          auto* ind = (uint32_t*)indb.cpu();
          const uint32_t kGuTiles = (mq::kExpertInter + 7) / 8;
          ind[0] = kGuTiles * nu1; ind[1] = 1; ind[2] = 1;
          ind[3] = kGuTiles * nuM; ind[4] = 1; ind[5] = 1;
          ind[6] = kGuTiles * nu2; ind[7] = 1; ind[8] = 1;
          ind[9] = kGuTiles * nu3; ind[10] = 1; ind[11] = 1;
          ind[12] = kGuTiles * nu5; ind[13] = 1; ind[14] = 1;
          {
            ms::Enc e;
            e.use_resources({arena});
            for (int t = 0; t < Nv; t++) {
              mq::MoeDecodeArgs a; a.t_gate_up = qt; a.t_down = qt; a.n_routed = 6; a.has_shared = false;
              a.weights = bW.sub((size_t)t * 24, 24); a.x = bX.sub((size_t)t * D * 4, (size_t)D * 4);
              a.y = bY1.sub((size_t)t * D * 4, (size_t)D * 4); a.scratch = scr1;
              mq::encode_moe_decode_table_part(e, a, ptbl.sub((size_t)t * 6 * 24, 6 * 24), mq::MoePart::Routed);
              e.barrier();
            }
            mq::MoeDecodeArgs an; an.t_gate_up = qt; an.t_down = qt; an.n_routed = 6; an.has_shared = false;
            an.weights = bW; an.x = bX; an.y = bYn; an.scratch = scrn;
            mq::encode_moe_verify_routed(e, an, utbl, ptbl, Nv, 0, indb);
            e.wait();
          }
          int diff = 0;
          const uint32_t* u1 = (const uint32_t*)bY1.cpu(), *un = (const uint32_t*)bYn.cpu();
          int maxu = 0; float maxd = 0; const float *f1 = (const float*)bY1.cpu(), *fn = (const float*)bYn.cpu();
          for (int i = 0; i < Nv * D; i++) if (u1[i] != un[i]) { diff++; maxu = std::max(maxu, std::abs((int)u1[i] - (int)un[i])); maxd = std::max(maxd, std::fabs(f1[i] - fn[i])); }
          printf("  bitwise moe_verify %-7s (n=%d um8=%d): %d/%d differ max_ulp=%d max_abs=%.2e %s\n", mq::type_name(qt),
                 Nv, um8_mode, diff, Nv * D, maxu, maxd, diff ? "DIFF" : "BIT-EXACT");
          if (diff) fails++;
          // Also cover the non-indirect flat uniq-table path (sync verify fallback) under um8=0/1.
          if (qt == mq::QType::IQ1_S) {
            ms::Buffer utbl_flat = dev.alloc(8192);
            memset(utbl_flat.cpu(), 0, 8192);
            auto* utf = (mq::UniqueGuDesc*)utbl_flat.cpu();
            for (int u = 0; u < NU; u++) utf[u] = tmp_u[u];
            memset(bYn.cpu(), 0, (size_t)Nv * D * 4);
            {
              ms::Enc e;
              e.use_resources({arena});
              mq::MoeDecodeArgs an; an.t_gate_up = qt; an.t_down = qt; an.n_routed = 6; an.has_shared = false;
              an.weights = bW; an.x = bX; an.y = bYn; an.scratch = scrn;
              mq::encode_moe_verify_routed(e, an, utbl_flat, ptbl, Nv);
              e.wait();
            }
            int fdiff = 0;
            const uint32_t* fu1 = (const uint32_t*)bY1.cpu(), *fun = (const uint32_t*)bYn.cpu();
            for (int i = 0; i < Nv * D; i++) if (fu1[i] != fun[i]) fdiff++;
            printf("  bitwise moe_verify_flat %-7s (n=%d um8=%d): %d/%d differ %s\n", mq::type_name(qt), Nv,
                   um8_mode, fdiff, Nv * D, fdiff ? "DIFF" : "BIT-EXACT");
            if (fdiff) fails++;
            dev.release(utbl_flat);
          }
          dev.release(arena); dev.release(bX); dev.release(bW); dev.release(bY1); dev.release(bYn);
          dev.release(scr1); dev.release(scrn); dev.release(ptbl); dev.release(utbl); dev.release(indb);
        }
      }
    }
    if (prev_um8) setenv("MACSEEK_MOE_GU_UM8", prev_um8->c_str(), 1);
    else unsetenv("MACSEEK_MOE_GU_UM8");
  }
  printf(fails ? "FAILED (%d)\n" : "all OK\n", fails);
  return fails ? 1 : 0;
}
