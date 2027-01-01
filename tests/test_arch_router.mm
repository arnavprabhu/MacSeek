// Router: sqrt(softplus) + bias top-6 + normalize*1.5 (decode fused matvec, generic logits path).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "core/metal.hpp"
#include "kernels/arch.hpp"
#include "ref/arch_ref.hpp"
#include "ref/arch_testutil.hpp"

using namespace ms;

static Buffer up(const void* p, size_t n) {
  Buffer b = Device::get().alloc(n);
  memcpy(b.cpu(), p, n);
  return b;
}

// Compare GPU ids/weights with the reference; a different pick is accepted only for a near-tie (key gap < tol).
static bool check_token(const float* logits, const float* bias, const int* gid, const float* gw, int t, int& ties) {
  int rid[6];
  float rw[6];
  ref_arch::router(logits, bias, rid, rw);
  bool same = true;
  for (int k = 0; k < 6; k++) same &= gid[k] == rid[k];
  if (same) {
    for (int k = 0; k < 6; k++)
      if (std::fabs(gw[k] - rw[k]) > 1e-5f + 1e-5f * std::fabs(rw[k])) {
        printf("  token %d weight %d: got %.8g ref %.8g\n", t, k, gw[k], rw[k]);
        return false;
      }
    return true;
  }
  auto key = [&](int e) { return std::sqrt(std::log1p(std::exp((double)logits[e]))) + bias[e]; };
  for (int k = 0; k < 6; k++)
    if (gid[k] != rid[k] && std::fabs(key(gid[k]) - key(rid[k])) > 1e-5) {
      printf("  token %d slot %d: got expert %d (key %.9g) ref %d (key %.9g)\n", t, k, gid[k], key(gid[k]), rid[k],
             key(rid[k]));
      return false;
    }
  ties++;
  return true;
}

// Verify encode_router_fused_n matches n repeated single-token calls bit-for-bit (and BF16 == F32 when has_bf16).
static bool check_fused_n_bitwise(const char* label, Buffer bW, Buffer bWbf, bool has_bf16, Buffer bb,
                                  const arch::Scratch& s, arch_test::Rng& r) {
  auto& d = Device::get();
  Buffer bx_n = d.alloc(8 * 5120 * 4);
  Buffer bid_1 = d.alloc(24), bw_1 = d.alloc(24);
  Buffer bid_n = d.alloc(8 * 24), bw_n = d.alloc(8 * 24);
  Buffer bid_n_bf = d.alloc(8 * 24), bw_n_bf = d.alloc(8 * 24);
  std::vector<float> x_n(8 * 5120), ref_log(8 * 384), ref_w(8 * 6);
  std::vector<int> ref_id(8 * 6);
  bool all_ok = true;
  for (int n = 2; n <= 8; n++) {
    r.fill_normal(x_n.data(), (size_t)n * 5120, 1.0f);
    memcpy(bx_n.cpu(), x_n.data(), (size_t)n * 5120 * 4);
    for (int t = 0; t < n; t++) {
      { Enc e; arch::encode_router_fused(e, bx_n.sub((size_t)t * 5120 * 4, 5120 * 4), bW, bb, bid_1, bw_1, s, false); e.wait(); }
      memcpy(&ref_log[(size_t)t * 384], s.router_logits.cpu(), 384 * 4);
      memcpy(&ref_id[(size_t)t * 6], bid_1.cpu(), 24);
      memcpy(&ref_w[(size_t)t * 6], bw_1.cpu(), 24);
    }
    { Enc e; arch::encode_router_fused_n(e, bx_n, bW, bb, bid_n, bw_n, n, s, false); e.wait(); }
    bool f32_exact = memcmp(ref_log.data(), s.router_logits.cpu(), (size_t)n * 384 * 4) == 0 &&
                     memcmp(ref_id.data(), bid_n.cpu(), (size_t)n * 24) == 0 &&
                     memcmp(ref_w.data(), bw_n.cpu(), (size_t)n * 24) == 0;
    bool bf16_exact = true;
    if (has_bf16) {
      { Enc e; arch::encode_router_fused_n(e, bx_n, bWbf, bb, bid_n_bf, bw_n_bf, n, s, true); e.wait(); }
      bf16_exact = memcmp(ref_log.data(), s.router_logits.cpu(), (size_t)n * 384 * 4) == 0 &&
                   memcmp(ref_id.data(), bid_n_bf.cpu(), (size_t)n * 24) == 0 &&
                   memcmp(ref_w.data(), bw_n_bf.cpu(), (size_t)n * 24) == 0 &&
                   memcmp(bid_n.cpu(), bid_n_bf.cpu(), (size_t)n * 24) == 0 &&
                   memcmp(bw_n.cpu(), bw_n_bf.cpu(), (size_t)n * 24) == 0;
    }
    if (!f32_exact || !bf16_exact) {
      printf("  router_fused_n %s n=%d: FAIL (f32_vs_1=%s bf16_vs_f32=%s)\n", label, n, f32_exact ? "ok" : "FAIL",
             bf16_exact ? "ok" : "FAIL");
      all_ok = false;
    }
  }
  printf("router_fused_n %s n=2..8 bitwise (vs single-token%s): %s\n", label, has_bf16 ? " & BF16==F32" : "",
         all_ok ? "ok" : "FAIL");
  return all_ok;
}

int main() {
  arch_test::Rng r(42);
  auto& d = Device::get();
  auto s = arch::Scratch::create(64, 4);
  bool ok = true;

  // 1) generic top-k from logits, n tokens
  for (int n : {1, 5, 2048}) {
    std::vector<float> logits(n * 384), bias(384);
    r.fill_normal(logits.data(), logits.size(), 3.0f);
    for (int i = 0; i < n * 384; i += 97) logits[i] = 30.0f + r.normal();  // softplus threshold branch
    for (int i = 5; i < n * 384; i += 89) logits[i] = -25.0f;              // tiny-softplus branch
    r.fill_normal(bias.data(), 384, 0.3f);
    Buffer bl = up(logits.data(), logits.size() * 4), bb = up(bias.data(), 384 * 4);
    Buffer bid = d.alloc(n * 24), bw = d.alloc(n * 24);
    { Enc e; arch::encode_router_topk(e, bl, bb, bid, bw, n); e.wait(); }
    int ties = 0;
    bool o = true;
    for (int t = 0; t < n && o; t++)
      o &= check_token(&logits[t * 384], bias.data(), (int*)bid.cpu() + t * 6, (float*)bw.cpu() + t * 6, t, ties);
    printf("router_topk n=%d: %s (near-ties %d)\n", n, o ? "ok" : "FAIL", ties);
    ok &= o;
  }

  // 2) fused decode matvec + top-k (synthetic and real layer-0 router)
  std::vector<float> W(384 * 5120), bias(384), x(5120);
  r.fill_normal(W.data(), W.size(), 0.02f);
  r.fill_normal(bias.data(), 384, 0.1f);
  bool real = false;
  for (int pass = 0; pass < 2; pass++) {
    if (pass == 1) {
      real = arch_test::read_tensor_f32("blk.0.ffn_gate_inp.weight", W) && arch_test::read_tensor_f32("blk.0.exp_probs_b.bias", bias);
      if (!real) { printf("real router check skipped (model not present)\n"); break; }
    }
    Buffer bW = up(W.data(), W.size() * 4), bb = up(bias.data(), 384 * 4), bx = d.alloc(5120 * 4);
    Buffer bid = d.alloc(24), bw = d.alloc(24);
    for (int G : {48, 96, 24, 384}) {
      arch::options().router_groups = G;
      int ties = 0;
      bool o = true;
      for (int it = 0; it < 20 && o; it++) {
        r.fill_normal(x.data(), 5120, 1.0f);
        memcpy(bx.cpu(), x.data(), 5120 * 4);
        { Enc e; arch::encode_router_fused(e, bx, bW, bb, bid, bw, s); e.wait(); }
        std::vector<float> logits(384);
        for (int e = 0; e < 384; e++) {
          double a = 0;
          for (int i = 0; i < 5120; i++) a += (double)W[e * 5120 + i] * x[i];
          logits[e] = (float)a;
        }
        if (it == 0) o &= arch_test::close("fused logits", (float*)s.router_logits.cpu(), logits.data(), 384, 1e-5f, 1e-4f);
        o &= check_token(logits.data(), bias.data(), (int*)bid.cpu(), (float*)bw.cpu(), it, ties);
      }
      printf("router_fused %s G=%d: %s (near-ties %d)\n", pass ? "real blk.0" : "synthetic", G, o ? "ok" : "FAIL", ties);
      ok &= o;
    }
    arch::options().router_groups = 96;
    // stress: 300 fused router dispatches in one command buffer, identical results
    const int R = 300;
    Buffer sid = d.alloc(R * 24), sw = d.alloc(R * 24);
    { Enc e; for (int i = 0; i < R; i++) { arch::encode_router_fused(e, bx, bW, bb, sid.sub(i * 24, 24), sw.sub(i * 24, 24), s); e.barrier(); } e.wait(); }
    int bad = 0;
    for (int i = 1; i < R; i++) bad += memcmp((char*)sid.cpu() + i * 24, sid.cpu(), 24) || memcmp((char*)sw.cpu() + i * 24, sw.cpu(), 24);
    printf("router_fused %d-dispatch stress: %s (%d differ)\n", R, bad ? "FAIL" : "ok", bad);
    ok &= bad == 0;
    if (pass == 0) {
      ok &= check_fused_n_bitwise("synthetic f32", bW, Buffer{}, false, bb, s, r);
      // Exact-BF16 synthetic weights: zero out low 16 bits of W so F32 and BF16 paths must be bit-identical.
      std::vector<float> Wbf_f32(W.size());
      std::vector<uint16_t> Wbf(W.size());
      const uint32_t* wu = (const uint32_t*)W.data();
      uint32_t* wbf_u = (uint32_t*)Wbf_f32.data();
      for (size_t i = 0; i < W.size(); i++) {
        wbf_u[i] = wu[i] & 0xFFFF0000u;
        Wbf[i] = (uint16_t)(wu[i] >> 16);
      }
      Buffer bWbf_f32 = up(Wbf_f32.data(), Wbf_f32.size() * 4);
      Buffer bWbf = up(Wbf.data(), Wbf.size() * 2);
      ok &= check_fused_n_bitwise("synthetic bf16", bWbf_f32, bWbf, true, bb, s, r);
    }
    if (pass == 1) {
      // Bitwise check: verify real blk.0.ffn_gate_inp is exact BF16 and arch_router_fused_bf16 is bit-identical to F32.
      uint32_t lo = 0;
      std::vector<uint16_t> Wbf(W.size());
      const uint32_t* wu = (const uint32_t*)W.data();
      for (size_t i = 0; i < W.size(); i++) { lo |= (wu[i] & 0xFFFFu); Wbf[i] = (uint16_t)(wu[i] >> 16); }
      if (lo == 0) {
        Buffer bWbf = up(Wbf.data(), Wbf.size() * 2);
        Buffer bid_bf = d.alloc(24), bw_bf = d.alloc(24);
        std::vector<float> ref_log(384);
        { Enc e; arch::encode_router_fused(e, bx, bW, bb, bid, bw, s, false); e.wait(); }
        memcpy(ref_log.data(), s.router_logits.cpu(), 384 * 4);
        { Enc e; arch::encode_router_fused(e, bx, bWbf, bb, bid_bf, bw_bf, s, true); e.wait(); }
        bool exact = memcmp(ref_log.data(), s.router_logits.cpu(), 384 * 4) == 0 &&
                     memcmp(bid.cpu(), bid_bf.cpu(), 24) == 0 && memcmp(bw.cpu(), bw_bf.cpu(), 24) == 0;
        printf("router_fused_bf16 real blk.0 bitwise == F32: %s\n", exact ? "ok" : "FAIL");
        ok &= exact;
        ok &= check_fused_n_bitwise("real blk.0", bW, bWbf, true, bb, s, r);
      } else {
        printf("router_fused_bf16 skipped (real blk.0 has non-zero low 16 bits)\n");
        ok &= check_fused_n_bitwise("real blk.0 f32", bW, Buffer{}, false, bb, s, r);
      }
    }
  }
  printf(ok ? "test_arch_router: ALL OK\n" : "test_arch_router: FAILED\n");
  return ok ? 0 : 1;
}
