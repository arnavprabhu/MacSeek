// Host encode functions of the quant module.
#import <Metal/Metal.h>
#include "kernels/quant.hpp"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
#include "core/env.hpp"
#include "kernels/quant_grids.h"

namespace ms::q {

using detail::kname;
using detail::moe_routed_name;
using detail::moe_shared_name;

namespace {

void skip_ws(std::string_view& sv) {
  while (!sv.empty() &&
         (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n' ||
          sv.front() == '\r' || sv.front() == '\v' || sv.front() == '\f')) {
    sv.remove_prefix(1);
  }
}

bool consume_literal(std::string_view& sv, std::string_view lit) {
  if (!sv.starts_with(lit)) return false;
  sv.remove_prefix(lit.size());
  return true;
}

bool parse_int(std::string_view& sv, int& out) {
  skip_ws(sv);
  int val = 0;
  const char* begin = sv.data();
  const char* end = begin + sv.size();
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc{}) return false;
  sv.remove_prefix(static_cast<size_t>(ptr - begin));
  out = val;
  return true;
}

struct QMvArgs {  // must match quant_common.h
  uint32_t rows, cols, row_bytes, rows_per_group, x_group_stride, accumulate, ksplit, n, x_stride, y_stride;
};

// GPU block geometry (dense types use a virtual 256-element block)
int gpu_qk(QType t) { return block_elems(t) == 1 ? 256 : block_elems(t); }

[[noreturn]] void die(const char* what, QType t, int rows, int cols) {
  fprintf(stderr, "macseek quant: %s unsupported (type %s[%d] rows %d cols %d)\n", what, type_name(t), (int)t, rows, cols);
  abort();
}

// lanes cooperating on one block in the matvec kernels (must match quant_blocks.h)
int gpu_lpb(QType t) {
  switch (t) {
    case QType::F32: case QType::F16: case QType::BF16: return 32;
    case QType::Q4_0: case QType::Q8_0: case QType::MXFP4: case QType::Q1_0: return 4;
    case QType::IQ2_S: case QType::IQ3_XXS: case QType::IQ3_S: return 8;
    default: return 16;
  }
}
int gpu_epl(QType t) { return gpu_qk(t) / gpu_lpb(t); }

// Launch heuristic (from bench_qmatvec --sweep on M5 Pro): split K until each simdgroup runs ~1-2 block iterations
// (memory-level parallelism matters more than x reuse), 256-thread threadgroups, more rows per simdgroup only for
// tall matrices.
MvCfg auto_cfg(QType t, int rows, int cols) {
  MvCfg c;
  const int bpi = 32 / gpu_lpb(t);
  const int iters = (cols / gpu_qk(t) + bpi - 1) / bpi;
  if (t == QType::IQ2_S || t == QType::IQ3_XXS || t == QType::IQ3_S) {
    c.nr = rows >= 8192 ? 4 : rows >= 1024 ? 2 : 1; c.ks = 1; c.rsg = 2;
    return c;
  }
  if (t == QType::Q1_0) {
    c.nr = rows >= 1024 ? 4 : 1; c.ks = 1; c.rsg = rows >= 8192 ? 2 : 1;
    return c;
  }
  if (t == QType::IQ1_S || t == QType::IQ1_M || t == QType::IQ2_XXS || t == QType::IQ2_XS) {  // ALU-bound decode
    c.nr = rows >= 1024 ? 4 : 1; c.ks = iters >= 8 ? 2 : 1; c.rsg = 2;
    return c;
  }
  if (t == QType::Q5_K || t == QType::Q4_K) {  // higher register pressure: fewer rows/sg keeps occupancy high (bench_qmatvec --sweep)
    if (cols <= 1536 && rows >= 8192) { c.nr = 2; c.rsg = 2; c.ks = 1; return c; }
    c.nr = 1;
    if (rows >= 65536 || (cols <= 2560 && rows >= 4096)) { c.ks = 1; c.rsg = 4; return c; }
    c.ks = iters >= 8 ? 4 : (iters >= 4 ? 2 : 1);
    c.rsg = std::max(1, 4 / c.ks);
    return c;
  }
  c.nr = rows >= 8192 ? 4 : rows >= 2048 ? 2 : 1;
  c.ks = 1;
  while (c.ks < 32 && c.ks * 2 <= iters && (c.ks < 8 || (long)rows / c.nr * c.ks < 4096)) c.ks *= 2;
  c.rsg = std::max(1, 8 / c.ks);
  return c;
}

// Gate branchless ALU sign/grid paths for Q1_0, IQ2_XXS, IQ2_XS (0 = baseline constant LUT default, 1 = opt-in ALU).
bool quant_alu_lut_enabled() {
  static const bool v = env_int("MACSEEK_QUANT_ALU_LUT", 0) != 0;
  return v;
}
bool quant_alu_lut_type(QType t) {
  return t == QType::Q1_0 || t == QType::IQ2_XXS || t == QType::IQ2_XS;
}
void* quant_pipeline(QType t, const std::string& fn) {
  if (quant_alu_lut_enabled() && quant_alu_lut_type(t)) return Device::get().pipeline(fn, {{0, 1}});
  return Device::get().pipeline(fn);
}

}  // namespace

void encode_matvec(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& x, const Buffer& y,
                   bool accumulate, int groups, MvCfg cfg) {
  const char* kn = kname(t);
  if (!kn || cols % gpu_qk(t) != 0 || groups < 1 || rows % groups != 0) die("matvec", t, rows, cols);
  MvCfg a = auto_cfg(t, rows, cols);
  if (cfg.nr) a.nr = cfg.nr;
  if (cfg.rsg) a.rsg = cfg.rsg;
  if (cfg.ks) a.ks = cfg.ks;
  static const long env_nr = env_int("MACSEEK_MV_NR", 0), env_rsg = env_int("MACSEEK_MV_RSG", 0),
                    env_ks = env_int("MACSEEK_MV_KS", 0);
  if (env_nr) a.nr = (int)env_nr;
  if (env_rsg) a.rsg = (int)env_rsg;
  if (env_ks) a.ks = (int)env_ks;
  if (groups > 1) {  // every simdgroup's NR rows must stay inside one group
    while ((rows / groups) % a.nr) a.nr /= 2;
  }
  QMvArgs args{(uint32_t)rows, (uint32_t)cols, (uint32_t)row_bytes(t, cols), (uint32_t)(rows / groups),
               (uint32_t)cols, accumulate ? 1u : 0u, (uint32_t)a.ks, 1, (uint32_t)cols, (uint32_t)rows};
  static void* pso_mv[48][5] = {};
  const int ti = (int)t, ni = a.nr <= 4 ? a.nr : 0;
  void* pso = (ti >= 0 && ti < 48 && ni > 0) ? pso_mv[ti][ni] : nullptr;
  if (!pso) {
    std::string fn = std::string("q_mv_") + kn + "_r" + std::to_string(a.nr);
    pso = quant_pipeline(t, fn);
    if (ti >= 0 && ti < 48 && ni > 0) pso_mv[ti][ni] = pso;
  }
  e.set_pipeline(pso);
  e.set_buffer(0, W); e.set_buffer(1, x); e.set_buffer(2, y);
  e.set_value(3, args);
  const int rows_per_tg = a.nr * a.rsg;
  e.set_threadgroup_memory(0, sizeof(float) * rows_per_tg * a.ks);
  e.dispatch_groups((rows + rows_per_tg - 1) / rows_per_tg, 1, 1, 32 * a.rsg * a.ks);
}

MvCfg matvec_cfg(QType t, int rows, int cols) {
  MvCfg a = auto_cfg(t, rows, cols);
  static const long env_nr = env_int("MACSEEK_MV_NR", 0), env_rsg = env_int("MACSEEK_MV_RSG", 0),
                    env_ks = env_int("MACSEEK_MV_KS", 0);
  if (env_nr) a.nr = (int)env_nr;
  if (env_rsg) a.rsg = (int)env_rsg;
  if (env_ks) a.ks = (int)env_ks;
  return a;
}

void encode_matvec_rmsnorm(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& x, const Buffer& norm_w,
                           float eps, const Buffer& y, int tiles_per_tg) {
  const char* kn = kname(t);
  if (!kn || t == QType::IQ1_S || t == QType::IQ1_M || t == QType::IQ2_XXS || t == QType::IQ2_XS ||
      t == QType::IQ2_S || t == QType::IQ3_XXS || t == QType::IQ3_S || t == QType::Q1_0 ||
      t == QType::Q2_K || t == QType::Q3_K || t == QType::Q4_K || t == QType::Q4_0 ||
      t == QType::MXFP4 || cols % gpu_qk(t) != 0 || cols <= 1024)
    die("matvec_rmsnorm", t, rows, cols);
  const MvCfg a = matvec_cfg(t, rows, cols);
  QMvArgs args{(uint32_t)rows, (uint32_t)cols, (uint32_t)row_bytes(t, cols), (uint32_t)rows, (uint32_t)cols, 0u,
               (uint32_t)a.ks, 1, (uint32_t)cols, (uint32_t)rows};
  // arch_rmsnorm launch for one row of `cols`: T = min(1024, max(32, ceil(cols/4 / 32) * 32)) threads
  static const int env_tpt = (int)env_int("MACSEEK_MV_RN_TPT", 8);
  const int tpt = std::max(1, tiles_per_tg > 0 ? tiles_per_tg : env_tpt);
  struct { uint32_t dim; float eps; uint32_t nt, tpt; } na{(uint32_t)cols, eps,
      (uint32_t)std::min(1024, std::max(32, (cols / 4 + 31) / 32 * 32)), (uint32_t)tpt};
  std::string fn = std::string("q_mv_rn_") + kn + "_r" + std::to_string(a.nr);
  e.set_pipeline(fn.c_str());
  e.set_buffer(0, W); e.set_buffer(1, x); e.set_buffer(2, y);
  e.set_value(3, args); e.set_buffer(4, norm_w); e.set_bytes(5, &na, sizeof na);
  const int rows_per_tile = a.nr * a.rsg, ntiles = (rows + rows_per_tile - 1) / rows_per_tile;
  e.set_threadgroup_memory(0, sizeof(float) * rows_per_tile * a.ks);
  e.dispatch_groups((ntiles + tpt - 1) / tpt, 1, 1, 32 * a.rsg * a.ks);
}

void encode_matvec_n(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& X, const Buffer& Y, int n,
                     bool accumulate, int groups) {
  if (n == 1) { encode_matvec(e, t, W, rows, cols, X, Y, accumulate, groups); return; }
  // n >= 8: FP32 ALU work (n FMAs per weight) exceeds the weight-streaming time; the tensor-API tile path wins
  static const long mm_min = env_int("MACSEEK_MVN_MM_MIN", 8);
  if (mm_min > 0 && n >= mm_min && groups == 1 && cols % 128 == 0 && matmul_supported(t)) {
    encode_matmul(e, t, W, rows, cols, X, Y, n, accumulate);
    return;
  }
  const char* kn = kname(t);
  if (!kn || n < 1 || n > 16 || cols % gpu_qk(t) != 0 || groups < 1 || rows % groups != 0) die("matvec_n", t, rows, cols);
  const int nt = n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16;
  static const long env_nr = env_int("MACSEEK_MVN_NR", 0), env_sg = env_int("MACSEEK_MVN_SG", 0);
  int nr = env_nr ? (int)env_nr : (nt >= 8 ? 1 : 2);
  int nsg = env_sg ? (int)env_sg : 8;
  while (nsg > 1 && (long)rows / (nr * nsg) < 160) nsg /= 2;  // keep enough threadgroups for small matrices
  if (groups > 1) while ((rows / groups) % (nr * nsg)) { if (nsg > 1) nsg /= 2; else nr /= 2; }
  QMvArgs args{(uint32_t)rows, (uint32_t)cols, (uint32_t)row_bytes(t, cols), (uint32_t)(rows / groups), (uint32_t)cols,
               accumulate ? 1u : 0u, 1u, (uint32_t)n, (uint32_t)(cols * groups), (uint32_t)rows};
  static void* pso_mvn[48][3][4] = {};
  const int ti = (int)t, ni = (nr >= 1 && nr <= 2) ? nr : 0;
  const int nti = nt == 2 ? 0 : nt == 4 ? 1 : nt == 8 ? 2 : 3;
  void* pso = (ti >= 0 && ti < 48 && ni > 0) ? pso_mvn[ti][ni][nti] : nullptr;
  if (!pso) {
    std::string fn = std::string("q_mvn_") + kn + "_r" + std::to_string(nr) + "_n" + std::to_string(nt);
    pso = quant_pipeline(t, fn);
    if (ti >= 0 && ti < 48 && ni > 0) pso_mvn[ti][ni][nti] = pso;
  }
  e.set_pipeline(pso);
  e.set_buffer(0, W); e.set_buffer(1, X); e.set_buffer(2, Y);
  e.set_value(3, args);
  const int ck = (32 / gpu_lpb(t)) * gpu_qk(t);
  e.set_threadgroup_memory(0, sizeof(uint16_t) * n * ck);
  const int rows_per_tg = nr * nsg;
  e.dispatch_groups((rows + rows_per_tg - 1) / rows_per_tg, 1, 1, 32 * nsg);
}

void encode_matvec_exact_n(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& X, const Buffer& Y, int n,
                           bool accumulate, int groups) {
  const char* kn = kname(t);
  if (!kn || !matvec_exact_supported(t) || n < 1 || n > 8 || cols % gpu_qk(t) != 0 || groups < 1 || rows % groups != 0)
    die("matvec_exact_n", t, rows, cols);
  if (n == 1) { encode_matvec(e, t, W, rows, cols, X, Y, accumulate, groups); return; }
  // Match encode_matvec's exact ks so every row's K-split reduction order is bit-identical to n=1,
  // using virtual-ks (all splits inside one simdgroup, zero barriers, tiny per-sg TG tot[], full nsg occupancy).
  MvCfg a = matvec_cfg(t, rows, cols);
  static const long env_nr = env_int("MACSEEK_MVB_NR", 0), env_nsg = env_int("MACSEEK_MVB_NSG", 0);
  static const bool kquant_exact = env_int("MACSEEK_MVB_KQUANT_EXACT", 1) != 0;
  const bool use_dot_fallback = !kquant_exact && (t == QType::Q2_K || t == QType::Q3_K || t == QType::Q4_K);
  const int nt = n <= 2 ? 2 : n <= 4 ? 4 : n <= 6 ? 6 : 8;
  const int def_nr = (nt <= 4 && t != QType::Q5_K && t != QType::Q4_K && rows > 1024) ? 2 : 1;
  int nr = env_nr ? std::min<int>((int)env_nr, nt <= 6 ? 2 : 1) : def_nr;
  if (groups > 1) while (nr > 1 && (rows / groups) % nr != 0) nr /= 2;
  int nsg = env_nsg ? (int)env_nsg : 8;
  while (nsg > 1 && (long)rows / (nr * nsg) < 160) nsg /= 2;
  if (groups > 1) while (nsg > 1 && (rows / groups) % (nr * nsg) != 0) nsg /= 2;
  QMvArgs args{(uint32_t)rows, (uint32_t)cols, (uint32_t)row_bytes(t, cols), (uint32_t)(rows / groups), (uint32_t)cols,
               accumulate ? 1u : 0u, (uint32_t)a.ks, (uint32_t)n, (uint32_t)(cols * groups), (uint32_t)rows};
  static void* pso_mvb[48][3][4][2] = {};
  const int ti = (int)t, ni = nr <= 2 ? nr : 0, nti = nt / 2 - 1, fi = use_dot_fallback ? 1 : 0;
  void* pso = (ti >= 0 && ti < 48 && ni > 0) ? pso_mvb[ti][ni][nti][fi] : nullptr;
  if (!pso) {
    std::string fn = std::string("q_mv_b_") + kn + (use_dot_fallback ? "_dot_r" : "_r") + std::to_string(nr) + "_n" +
                     std::to_string(nt);
    pso = quant_pipeline(t, fn);
    if (ti >= 0 && ti < 48 && ni > 0) pso_mvb[ti][ni][nti][fi] = pso;
  }
  e.set_pipeline(pso);
  e.set_buffer(0, W); e.set_buffer(1, X); e.set_buffer(2, Y);
  e.set_value(3, args);
  const int rows_per_tg = nr * nsg;
  const int ck = (32 / gpu_lpb(t)) * gpu_qk(t);
  e.set_threadgroup_memory(0, sizeof(float) * n * ck);
  e.dispatch_groups((rows + rows_per_tg - 1) / rows_per_tg, 1, 1, 32 * nsg);
}

// ---------------------------------------------------------------- prefill matmul
void encode_matmul(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& X, const Buffer& Y, int n,
                   bool accumulate);
namespace {
struct QMmArgs { uint32_t n, rows, cols, row_bytes, x_stride, y_stride, accumulate, y_f16; };
struct MmTile { int tm, tn, nsg, nbuf; };
bool parse_mm_tile(std::string_view sv, MmTile& out) {
  int tm = 0, tn = 0, nbuf = 0;
  if (!parse_int(sv, tm) || !consume_literal(sv, "x") || !parse_int(sv, tn) ||
      !consume_literal(sv, "_b") || !parse_int(sv, nbuf)) {
    return false;
  }
  int nsg = (tm == 128 && tn == 128) ? 8 : 4;
  if (consume_literal(sv, "_s")) {
    int sg = 0;
    if (!parse_int(sv, sg)) return false;
    nsg = sg;
  }
  skip_ws(sv);
  if (!sv.empty()) return false;
  out = MmTile{tm, tn, nsg, nbuf};
  return true;
}
// fused dequant-tile kernel shape: 64-token tiles for small n, 128-token tiles otherwise (bench_qmatmul)
MmTile mm_tile(int n) {
  static const std::string env = env_str("MACSEEK_MM_TILE", "");
  MmTile r = n <= 32 ? MmTile{32, 64, 4, 2} : n <= 96 ? MmTile{64, 64, 4, 2} : MmTile{128, 64, 4, 2};
  if (!env.empty()) parse_mm_tile(env, r);
  return r;
}
constexpr size_t kDeqScratchMin = (size_t)80 << 20;  // covers L.q_b (32768x1280) and L.o_b (5120x8192) without growing
constexpr size_t kDeqScratchCap = (size_t)1 << 30;
size_t align256(size_t v) { return (v + 255) & ~(size_t)255; }
// Enc uses commandBufferWithUnretainedReferences, so a replaced scratch buffer must stay owned until `e` completes.
void defer_release(Enc& e, Buffer old) {
  if (!old) return;
  if (id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)e.cmdbuf()) {
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
      Buffer rel = old;
      Device::get().release(rel);
    }];
  }
}
Buffer& mm_scratch(Enc& e, size_t bytes) {
  static Buffer b;
  if (b.size < bytes) {
    Buffer old = b;
    b = Device::get().alloc(std::max(bytes, (size_t)64 << 20), "quant.mm.x16");
    defer_release(e, old);
  }
  return b;
}
Buffer& deq_scratch(Enc& e, size_t bytes) {
  static Buffer b;
  if (b.size < bytes) {
    Buffer old = b;
    b = Device::get().alloc(std::max(bytes, kDeqScratchMin), "quant.mm.w16");
    defer_release(e, old);
  }
  return b;
}
// n at/above which the weight is dequantized to half once and multiplied by the dense GEMM (0 = never)
int predeq_min_n() { static const int v = (int)env_int("MACSEEK_MM_PREDEQ_N", 512); return v; }
void check_matmul_args(QType t, int rows, int cols, int n) {
  if (!matmul_supported(t) || rows < 1 || cols < 1 || cols % 128 != 0 || cols % block_elems(t) != 0 || n < 1)
    die("matmul", t, rows, cols);
}
bool should_predeq(QType t, int rows, int cols, int n) {
  return block_elems(t) > 1 && predeq_min_n() > 0 && n >= predeq_min_n() &&
         (size_t)rows * cols * 2 <= kDeqScratchCap;
}
void encode_deq_f16(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& w16) {
  uint32_t d[4] = {(uint32_t)rows, (uint32_t)cols, (uint32_t)row_bytes(t, cols), 0};
  std::string dn = std::string("q_deq_f16_") + kname(t);
  e.set_pipeline(quant_pipeline(t, dn));
  e.set_buffer(0, W); e.set_buffer(1, w16); e.set_bytes(2, d, 16);
  const int epl = gpu_epl(t);
  e.dispatch_threads(cols / epl, rows, 1, 64, 1);
}
void encode_mm_f16(Enc& e, const Buffer& w16, int rows, int cols, const Buffer& X16, const Buffer& Y, int n,
                   bool accumulate, int x_stride, int y_stride, bool y_f16) {
  QMmArgs args{(uint32_t)n, (uint32_t)rows, (uint32_t)cols, (uint32_t)(cols * 2),
               (uint32_t)(x_stride ? x_stride : cols), (uint32_t)(y_stride ? y_stride : rows),
               accumulate ? 1u : 0u, y_f16 ? 1u : 0u};
  e.set_pipeline("q_mm_f16_64x128");
  e.set_buffer(0, w16); e.set_buffer(1, X16); e.set_buffer(2, Y);
  e.set_value(3, args);
  e.dispatch_groups((rows + 127) / 128, (n + 63) / 64, 1, 128);
}
void encode_matmul_h_direct(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& X16, const Buffer& Y,
                            int n, bool accumulate, int x_stride, int y_stride, bool y_f16) {
  const char* kn = kname(t);
  QMmArgs args{(uint32_t)n, (uint32_t)rows, (uint32_t)cols, (uint32_t)row_bytes(t, cols),
               (uint32_t)(x_stride ? x_stride : cols), (uint32_t)(y_stride ? y_stride : rows),
               accumulate ? 1u : 0u, y_f16 ? 1u : 0u};
  std::string fn;
  int tm, tn, nsg;
  if (block_elems(t) == 1) {  // dense: right operand straight from device memory
    tm = 64; tn = 128; nsg = 4;
    fn = std::string("q_mm_") + kn + "_64x128";
    e.set_pipeline(fn.c_str());
  } else {
    MmTile mt = mm_tile(n);
    tm = mt.tm; tn = mt.tn; nsg = mt.nsg;
    fn = std::string("q_mm_") + kn + "_" + std::to_string(tm) + "x" + std::to_string(tn) + "_b" + std::to_string(mt.nbuf) +
         (nsg == 4 || (tm == 128 && tn == 128) ? "" : "_s" + std::to_string(nsg));
    e.set_pipeline(quant_pipeline(t, fn));
    e.set_threadgroup_memory(0, sizeof(uint16_t) * tn * 128 * mt.nbuf);
  }
  e.set_buffer(0, W); e.set_buffer(1, X16); e.set_buffer(2, Y);
  e.set_value(3, args);
  e.dispatch_groups((rows + tn - 1) / tn, (n + tm - 1) / tm, 1, 32 * nsg);
}
}  // namespace

void encode_f32_to_f16(Enc& e, const Buffer& X, const Buffer& X16, size_t count) {
  uint32_t n4 = (uint32_t)(count / 4);
  e.set_pipeline("q_f32_to_f16");
  e.set_buffer(0, X); e.set_buffer(1, X16); e.set_value(2, n4);
  e.dispatch_threads(n4, 1, 1, 256);
}

void encode_matmul_h(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& X16, const Buffer& Y, int n,
                     bool accumulate, int x_stride, int y_stride, bool y_f16) {
  check_matmul_args(t, rows, cols, n);
  if (should_predeq(t, rows, cols, n)) {  // dequantize W once to half (shared module scratch; barriers around it), then the dense GEMM
    Buffer& w16 = deq_scratch(e, (size_t)rows * cols * 2);
    e.barrier();
    encode_deq_f16(e, t, W, rows, cols, w16);
    e.barrier();
    encode_mm_f16(e, w16, rows, cols, X16, Y, n, accumulate, x_stride, y_stride, y_f16);
    return;
  }
  encode_matmul_h_direct(e, t, W, rows, cols, X16, Y, n, accumulate, x_stride, y_stride, y_f16);
}

void encode_matmul_h_batch(Enc& e, const MatmulHItem* items, int count, int n) {
  if (count <= 0) return;
  std::vector<int> predeq_idx, direct_idx;
  predeq_idx.reserve(count);
  direct_idx.reserve(count);
  for (int i = 0; i < count; i++) {
    const MatmulHItem& it = items[i];
    check_matmul_args(it.t, it.rows, it.cols, n);
    if (should_predeq(it.t, it.rows, it.cols, n)) predeq_idx.push_back(i);
    else direct_idx.push_back(i);
  }
  if (!predeq_idx.empty()) {
    struct SubBatch { int begin, end; };
    std::vector<SubBatch> subs;
    std::vector<size_t> offs(predeq_idx.size()), bytes(predeq_idx.size());
    size_t max_sub_bytes = 0;
    for (int start = 0; start < (int)predeq_idx.size();) {
      int end = start;
      size_t cur = 0;
      while (end < (int)predeq_idx.size()) {
        const MatmulHItem& it = items[predeq_idx[end]];
        const size_t raw = (size_t)it.rows * it.cols * 2;
        const size_t aligned = align256(raw);
        if (end > start && cur + aligned > kDeqScratchCap) break;
        offs[end] = cur;
        bytes[end] = raw;
        cur += aligned;
        end++;
      }
      max_sub_bytes = std::max(max_sub_bytes, cur);
      subs.push_back({start, end});
      start = end;
    }
    Buffer& scratch = deq_scratch(e, max_sub_bytes);
    for (const SubBatch& sb : subs) {
      e.barrier();
      for (int k = sb.begin; k < sb.end; k++) {
        const MatmulHItem& it = items[predeq_idx[k]];
        encode_deq_f16(e, it.t, it.W, it.rows, it.cols, scratch.sub(offs[k], bytes[k]));
      }
      e.barrier();
      for (int k = sb.begin; k < sb.end; k++) {
        const MatmulHItem& it = items[predeq_idx[k]];
        encode_mm_f16(e, scratch.sub(offs[k], bytes[k]), it.rows, it.cols, it.X16, it.Y, n, it.accumulate,
                      it.x_stride, it.y_stride, it.y_f16);
      }
    }
  }
  // Dispatch non-predeq items without barriers (they do not touch deq_scratch and overlap concurrently with the last wave).
  for (int idx : direct_idx) {
    const MatmulHItem& it = items[idx];
    encode_matmul_h_direct(e, it.t, it.W, it.rows, it.cols, it.X16, it.Y, n, it.accumulate,
                           it.x_stride, it.y_stride, it.y_f16);
  }
}

void encode_matmul(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& X, const Buffer& Y, int n,
                   bool accumulate) {
  check_matmul_args(t, rows, cols, n);
  Buffer& x16 = mm_scratch(e, (size_t)n * cols * 2);
  e.barrier();  // earlier users of the shared scratch must finish
  encode_f32_to_f16(e, X, x16, (size_t)n * cols);
  e.barrier();
  encode_matmul_h(e, t, W, rows, cols, x16, Y, n, accumulate);
}

// ---------------------------------------------------------------- MoE decode
namespace {
struct QMoeArgs {  // must match quant_moe.metal
  uint32_t n_routed, has_shared, dim, inter, rb_gu_r, rb_d_r, rb_gu_s, rb_d_s, ksplit, tiles, overwrite, pad;
};
}  // namespace

size_t moe_decode_scratch_bytes() { return sizeof(float) * (kMaxRouted + 1) * kExpertInter; }

void encode_moe_decode(Enc& e, const MoeDecodeArgs& a) {
  if (a.n_routed < 0 || a.n_routed > kMaxRouted) die("moe_decode n_routed", a.t_gate_up, a.n_routed, 0);
  const int n_exp = a.n_routed + (a.has_shared ? 1 : 0);
  if (n_exp == 0) return;
  const char* r_gu = a.n_routed > 0 ? moe_routed_name(a.t_gate_up) : "iq1_s";
  const char* r_d = a.n_routed > 0 ? moe_routed_name(a.t_down) : "iq1_s";
  const char* s_n = a.has_shared ? moe_shared_name(a.t_shared) : "q6_k";
  if (!r_gu) die("moe_decode gate_up", a.t_gate_up, 0, 0);
  if (!r_d) die("moe_decode down", a.t_down, 0, 0);
  if (!s_n) die("moe_decode shared", a.t_shared, 0, 0);
  if (a.scratch.size < moe_decode_scratch_bytes()) die("moe_decode scratch too small", a.t_gate_up, 0, 0);
  static const long env_gu_nr = env_int("MACSEEK_MOE_GU_NR", 2), env_gu_ks = env_int("MACSEEK_MOE_GU_KS", 1),
                    env_gu_rsg = env_int("MACSEEK_MOE_GU_RSG", 4), env_d_nr = env_int("MACSEEK_MOE_D_NR", 4),
                    env_d_ks = env_int("MACSEEK_MOE_D_KS", 1), env_d_rsg = env_int("MACSEEK_MOE_D_RSG", 2);
  static const long env_sgu_nr = env_int("MACSEEK_MOE_SGU_NR", 1), env_sgu_ks = env_int("MACSEEK_MOE_SGU_KS", 1),
                    env_sgu_rsg = env_int("MACSEEK_MOE_SGU_RSG", 8), env_sd_nr = env_int("MACSEEK_MOE_SD_NR", 2),
                    env_sd_ks = env_int("MACSEEK_MOE_SD_KS", 1), env_sd_rsg = env_int("MACSEEK_MOE_SD_RSG", 4);
  QMoeArgs args{(uint32_t)a.n_routed, a.has_shared ? 1u : 0u, (uint32_t)kExpertDim, (uint32_t)kExpertInter,
                (uint32_t)row_bytes(a.t_gate_up, kExpertDim), (uint32_t)row_bytes(a.t_down, kExpertInter),
                (uint32_t)row_bytes(a.t_shared, kExpertDim), (uint32_t)row_bytes(a.t_shared, kExpertInter), 1, 0,
                a.overwrite_shared ? 1u : 0u, 0};
  const ExpertSlot& any = a.n_routed > 0 ? a.slot[0] : a.shared;
  auto slot_or = [&](int i, const Buffer ExpertSlot::*m) -> const Buffer& {
    return i < a.n_routed ? a.slot[i].*m : any.*m;
  };
  const Buffer h_s = a.scratch.sub((size_t)a.n_routed * kExpertInter * 4, (size_t)kExpertInter * 4);
  // 1) gate + up + swiglu -> scratch h[0..n_routed) and h[n_routed] (disjoint rows: concurrent)
  {
    const int nr = (int)env_gu_nr, ks = (int)env_gu_ks, rsg = (int)env_gu_rsg;
    const int rows_per_tg = nr * rsg;
    args.ksplit = ks;
    args.tiles = (kExpertInter + rows_per_tg - 1) / rows_per_tg;
    if (a.n_routed > 0) {
      std::string fn = std::string("q_moe_gu_r_") + r_gu + "_r" + std::to_string(nr);
      e.set_pipeline(quant_pipeline(a.t_gate_up, fn));
      e.set_buffer(0, a.x); e.set_buffer(1, a.scratch); e.set_value(2, args);
      e.set_buffer(3, a.weights.buf ? a.weights : a.scratch);
      for (int i = 0; i < kMaxRouted; i++) { e.set_buffer(4 + i, slot_or(i, &ExpertSlot::gate)); e.set_buffer(10 + i, slot_or(i, &ExpertSlot::up)); }
      e.set_threadgroup_memory(0, sizeof(float) * rows_per_tg * 2 * ks);
      e.dispatch_groups(args.tiles * a.n_routed, 1, 1, 32 * rsg * ks);
    }
    if (a.has_shared) {
      std::string fn = std::string("q_moe_gu_s_") + s_n + "_r" + std::to_string(nr);
      e.set_pipeline(quant_pipeline(a.t_shared, fn));
      e.set_buffer(0, a.x); e.set_buffer(1, h_s); e.set_value(2, args);
      e.set_buffer(3, a.shared.gate); e.set_buffer(4, a.shared.up);
      e.set_threadgroup_memory(0, sizeof(float) * rows_per_tg * 2 * ks);
      e.dispatch_groups(args.tiles, 1, 1, 32 * rsg * ks);
    }
  }
  e.barrier();
  // 2) down accumulated into y
  {
    const int nr = (int)env_d_nr, ks = (int)env_d_ks, rsg = (int)env_d_rsg;
    const int rows_per_tg = nr * rsg;
    args.ksplit = ks;
    if (a.n_routed > 0) {
      std::string fn = std::string("q_moe_down_r_") + r_d + "_r" + std::to_string(nr);
      e.set_pipeline(quant_pipeline(a.t_down, fn));
      e.set_buffer(0, a.scratch); e.set_buffer(1, a.y); e.set_value(2, args);
      for (int i = 0; i < kMaxRouted; i++) e.set_buffer(4 + i, slot_or(i, &ExpertSlot::down));
      e.set_threadgroup_memory(0, sizeof(float) * rows_per_tg * ks);
      e.dispatch_groups((kExpertDim + rows_per_tg - 1) / rows_per_tg, 1, 1, 32 * rsg * ks);
    }
    if (a.has_shared) {
      if (a.n_routed > 0) e.barrier();
      std::string fn = std::string("q_moe_down_s_") + s_n + "_r" + std::to_string(nr);
      e.set_pipeline(quant_pipeline(a.t_shared, fn));
      e.set_buffer(0, h_s); e.set_buffer(1, a.y); e.set_value(2, args);
      e.set_buffer(3, a.shared.down);
      e.set_threadgroup_memory(0, sizeof(float) * rows_per_tg * ks);
      e.dispatch_groups((kExpertDim + rows_per_tg - 1) / rows_per_tg, 1, 1, 32 * rsg * ks);
    }
  }
}

void encode_moe_decode_table(Enc& e, const MoeDecodeArgs& a, const Buffer& table) {
  encode_moe_decode_table_part(e, a, table, MoePart::All);
}

void encode_moe_decode_table_part(Enc& e, const MoeDecodeArgs& a, const Buffer& table, MoePart part) {
  if ((part == MoePart::SharedGu || part == MoePart::Shared || part == MoePart::SharedDown) && !a.has_shared) return;
  static const long env_gu_nr = env_int("MACSEEK_MOE_GU_NR", 2), env_gu_ks = env_int("MACSEEK_MOE_GU_KS", 1),
                    env_gu_rsg = env_int("MACSEEK_MOE_GU_RSG", 4), env_d_nr = env_int("MACSEEK_MOE_D_NR", 4),
                    env_d_ks = env_int("MACSEEK_MOE_D_KS", 1), env_d_rsg = env_int("MACSEEK_MOE_D_RSG", 2);
  static const long env_sgu_nr = env_int("MACSEEK_MOE_SGU_NR", 1), env_sgu_ks = env_int("MACSEEK_MOE_SGU_KS", 1),
                    env_sgu_rsg = env_int("MACSEEK_MOE_SGU_RSG", 8), env_sd_nr = env_int("MACSEEK_MOE_SD_NR", 2),
                    env_sd_ks = env_int("MACSEEK_MOE_SD_KS", 1), env_sd_rsg = env_int("MACSEEK_MOE_SD_RSG", 4);
  const bool gu_r = a.n_routed > 0 && (part == MoePart::All || part == MoePart::AfterSharedGu ||
                                       part == MoePart::Routed || part == MoePart::RoutedGu);
  const bool gu_s = a.has_shared && (part == MoePart::All || part == MoePart::SharedGu || part == MoePart::Shared);
  const bool d_r = a.n_routed > 0 && (part == MoePart::All || part == MoePart::AfterSharedGu ||
                                      part == MoePart::Routed || part == MoePart::RoutedDown);
  const bool d_s = a.has_shared && (part == MoePart::All || part == MoePart::AfterSharedGu || part == MoePart::Shared ||
                                    part == MoePart::SharedDown);
  const char* r_gu = gu_r ? moe_routed_name(a.t_gate_up) : "iq1_s";
  const char* r_d = d_r ? moe_routed_name(a.t_down) : "iq1_s";
  const char* s_n = (gu_s || d_s) ? moe_shared_name(a.t_shared) : "q6_k";
  if (!r_gu) die("moe_decode_table gate_up", a.t_gate_up, 0, 0);
  if (!r_d) die("moe_decode_table down", a.t_down, 0, 0);
  if (!s_n) die("moe_decode_table shared", a.t_shared, 0, 0);
  const Buffer h_s = a.scratch.sub((size_t)a.n_routed * kExpertInter * 4, (size_t)kExpertInter * 4);
  QMoeArgs args{(uint32_t)a.n_routed, d_s ? 1u : 0u, (uint32_t)kExpertDim, (uint32_t)kExpertInter,
                (uint32_t)row_bytes(a.t_gate_up, kExpertDim), (uint32_t)row_bytes(a.t_down, kExpertInter),
                (uint32_t)row_bytes(a.t_shared, kExpertDim), (uint32_t)row_bytes(a.t_shared, kExpertInter), 1, 0,
                a.overwrite_shared ? 1u : 0u, 0};
  auto moe_pso = [](void* (&cache)[48][5], QType t, int nr, const char* prefix, const char* tn) -> void* {
    const int ti = (int)t, ni = nr <= 4 ? nr : 0;
    if (ti >= 0 && ti < 48 && ni > 0 && cache[ti][ni]) return cache[ti][ni];
    void* p = quant_pipeline(t, std::string(prefix) + tn + "_r" + std::to_string(nr));
    if (ti >= 0 && ti < 48 && ni > 0) cache[ti][ni] = p;
    return p;
  };
  static void* pso_gu_tr[48][5] = {}, *pso_gu_s[48][5] = {}, *pso_dn_tr[48][5] = {}, *pso_dn_s[48][5] = {};
  if (gu_r || gu_s) {
    const int nr = a.gu_nr ? a.gu_nr : (int)env_gu_nr, ks = (int)env_gu_ks, rsg = a.gu_rsg ? a.gu_rsg : (int)env_gu_rsg;
    const int rows_per_tg = nr * rsg;
    args.ksplit = ks;
    args.tiles = (kExpertInter + rows_per_tg - 1) / rows_per_tg;
    if (gu_r) {
      e.set_pipeline(moe_pso(pso_gu_tr, a.t_gate_up, nr, "q_moe_gu_t_r_", r_gu));
      e.set_buffer(0, a.x); e.set_buffer(1, a.scratch); e.set_value(2, args);
      e.set_buffer(3, a.weights); e.set_buffer(4, table);
      e.set_threadgroup_memory(0, sizeof(float) * rows_per_tg * 2 * ks);
      e.dispatch_groups(args.tiles * a.n_routed, 1, 1, 32 * rsg * ks);
    }
    if (gu_s) {
      const int snr = env_sgu_nr ? (int)env_sgu_nr : nr, sks = env_sgu_ks ? (int)env_sgu_ks : ks,
                srsg = env_sgu_rsg ? (int)env_sgu_rsg : rsg;
      const int srpt = snr * srsg;
      QMoeArgs sargs = args;
      sargs.ksplit = sks;
      sargs.tiles = (kExpertInter + srpt - 1) / srpt;
      e.set_pipeline(moe_pso(pso_gu_s, a.t_shared, snr, "q_moe_gu_s_", s_n));
      e.set_buffer(0, a.x); e.set_buffer(1, h_s); e.set_value(2, sargs);
      e.set_buffer(3, a.shared.gate); e.set_buffer(4, a.shared.up);
      e.set_threadgroup_memory(0, sizeof(float) * srpt * 2 * sks);
      e.dispatch_groups(sargs.tiles, 1, 1, 32 * srsg * sks);
    }
  }
  if (!d_r && !d_s) return;
  if (gu_r || gu_s) e.barrier();
  {
    const int nr = a.d_nr ? a.d_nr : (int)env_d_nr, ks = (int)env_d_ks, rsg = a.d_rsg ? a.d_rsg : (int)env_d_rsg;
    const int rows_per_tg = nr * rsg;
    args.ksplit = ks;
    if (d_r) {
      e.set_pipeline(moe_pso(pso_dn_tr, a.t_down, nr, "q_moe_down_t_r_", r_d));
      e.set_buffer(0, a.scratch); e.set_buffer(1, a.y); e.set_value(2, args);
      e.set_buffer(4, table);
      e.set_threadgroup_memory(0, sizeof(float) * rows_per_tg * ks);
      e.dispatch_groups((kExpertDim + rows_per_tg - 1) / rows_per_tg, 1, 1, 32 * rsg * ks);
    }
    if (d_s) {
      if (d_r) e.barrier();
      const int snr = env_sd_nr ? (int)env_sd_nr : nr, sks = env_sd_ks ? (int)env_sd_ks : ks,
                srsg = env_sd_rsg ? (int)env_sd_rsg : rsg;
      const int srpt = snr * srsg;
      QMoeArgs sargs = args;
      sargs.ksplit = sks;
      e.set_pipeline(moe_pso(pso_dn_s, a.t_shared, snr, "q_moe_down_s_", s_n));
      e.set_buffer(0, h_s); e.set_buffer(1, a.y); e.set_value(2, sargs);
      e.set_buffer(3, a.shared.down);
      e.set_threadgroup_memory(0, sizeof(float) * srpt * sks);
      e.dispatch_groups((kExpertDim + srpt - 1) / srpt, 1, 1, 32 * srsg * sks);
    }
  }
}

size_t moe_verify_scratch_bytes(int max_n) {
  return sizeof(float) * (size_t)max_n * (kMaxRouted + 1) * kExpertInter;
}

void encode_moe_verify_shared(Enc& e, const MoeDecodeArgs& a, int n, bool do_gu, bool do_down) {
  if (!a.has_shared || (!do_gu && !do_down)) return;
  if (n < 1 || n > 8) die("moe_verify_shared n", a.t_shared, n, 0);
  const char* s_n = moe_shared_name(a.t_shared);
  if (!s_n) die("moe_verify_shared type", a.t_shared, 0, 0);
  static const long env_sgu_nr = env_int("MACSEEK_MOE_SGU_NR", 1), env_sgu_ks = env_int("MACSEEK_MOE_SGU_KS", 1),
                    env_sgu_rsg = env_int("MACSEEK_MOE_SGU_RSG", 8), env_sd_nr = env_int("MACSEEK_MOE_SD_NR", 2),
                    env_sd_ks = env_int("MACSEEK_MOE_SD_KS", 1), env_sd_rsg = env_int("MACSEEK_MOE_SD_RSG", 4);
  const int nt = n <= 2 ? 2 : n <= 4 ? 4 : n <= 6 ? 6 : 8;
  const Buffer h_s = a.scratch.sub((size_t)n * a.n_routed * kExpertInter * 4, (size_t)n * kExpertInter * 4);
  QMoeArgs args{(uint32_t)a.n_routed, 1u, (uint32_t)kExpertDim, (uint32_t)kExpertInter,
                (uint32_t)row_bytes(a.t_gate_up, kExpertDim), (uint32_t)row_bytes(a.t_down, kExpertInter),
                (uint32_t)row_bytes(a.t_shared, kExpertDim), (uint32_t)row_bytes(a.t_shared, kExpertInter),
                1, 0, a.overwrite_shared ? 1u : 0u, (uint32_t)n};
  auto pso_sb = [](void* (&cache)[48][3][4], QType t, int nr, int nt_, const char* prefix, const char* tn) -> void* {
    const int ti = (int)t, ni = nr <= 2 ? nr : 0, nti = nt_ / 2 - 1;
    if (ti >= 0 && ti < 48 && ni > 0 && cache[ti][ni][nti]) return cache[ti][ni][nti];
    void* p = quant_pipeline(t, std::string(prefix) + tn + "_r" + std::to_string(nr) + "_n" + std::to_string(nt_));
    if (ti >= 0 && ti < 48 && ni > 0) cache[ti][ni][nti] = p;
    return p;
  };
  static void* pso_gus[48][3][4] = {};
  static void* pso_ds[48][3][4] = {};
  if (do_gu) {
    const int nr = nt <= 6 ? std::min<int>((int)env_sgu_nr, 2) : 1;
    const int ks = (int)env_sgu_ks, rsg = (int)env_sgu_rsg;
    const int rows_per_tg = nr * rsg;
    args.ksplit = ks;
    e.set_pipeline(pso_sb(pso_gus, a.t_shared, nr, nt, "q_moe_gu_s_b_", s_n));
    e.set_buffer(0, a.x); e.set_buffer(1, h_s); e.set_value(2, args);
    e.set_buffer(3, a.shared.gate); e.set_buffer(4, a.shared.up);
    e.set_threadgroup_memory(0, sizeof(float) * nt * rows_per_tg * 2 * ks);
    e.dispatch_groups((kExpertInter + rows_per_tg - 1) / rows_per_tg, 1, 1, 32 * rsg * ks);
  }
  if (do_gu && do_down) e.barrier();
  if (do_down) {
    const int nr = nt <= 6 ? std::min<int>((int)env_sd_nr, 2) : 1;
    const int ks = (int)env_sd_ks, rsg = (int)env_sd_rsg;
    const int rows_per_tg = nr * rsg;
    args.ksplit = ks;
    e.set_pipeline(pso_sb(pso_ds, a.t_shared, nr, nt, "q_moe_down_s_b_", s_n));
    e.set_buffer(0, h_s); e.set_buffer(1, a.y); e.set_value(2, args); e.set_buffer(3, a.shared.down);
    e.set_threadgroup_memory(0, sizeof(float) * nt * rows_per_tg * ks);
    e.dispatch_groups((kExpertDim + rows_per_tg - 1) / rows_per_tg, 1, 1, 32 * rsg * ks);
  }
}

void encode_moe_verify_routed(Enc& e, const MoeDecodeArgs& a, const Buffer& uniq_table, const Buffer& ptr_table, int n,
                              int part, const Buffer& ind_buf) {
  if (a.n_routed <= 0 || n < 1 || n > 8) return;
  const char* r_gu = moe_routed_name(a.t_gate_up);
  const char* r_d = moe_routed_name(a.t_down);
  if (!r_gu) die("moe_verify_routed gate_up", a.t_gate_up, 0, 0);
  if (!r_d) die("moe_verify_routed down", a.t_down, 0, 0);
  static const long env_gu_ks = env_int("MACSEEK_MOE_GU_KS", 1),
                    env_d_nr = env_int("MACSEEK_MOE_D_NR", 4), env_d_ks = env_int("MACSEEK_MOE_D_KS", 1),
                    env_d_rsg = env_int("MACSEEK_MOE_D_RSG", 2);
  QMoeArgs args{(uint32_t)a.n_routed, 0u, (uint32_t)kExpertDim, (uint32_t)kExpertInter,
                (uint32_t)row_bytes(a.t_gate_up, kExpertDim), (uint32_t)row_bytes(a.t_down, kExpertInter),
                0u, 0u, 1, 0, 0u, (uint32_t)n};
  static void* pso_gur[48] = {};
  static void* pso_guru1[48] = {};
  static void* pso_guru2[48][3] = {};
  static void* pso_guruM[48] = {};
  static void* pso_dr[48][5] = {};
  static const long gu_dedup_env = env_int("MACSEEK_MOE_GU_DEDUP", -1);
  static const long gu_u2_mode = env_int("MACSEEK_MOE_GU_U2", 2);  // 0=u1+uM, 1=u1+u2_r1+uM3+, 2=u1+u2_r2+uM3+
  // 1) Routed gate+up+SwiGLU: auto uses indirect u1+uM (or u1+u2+uM3+) dedup on IQ1_S & IQ2_XXS.
  if (part == 0 || part == 1) {
    const int ks = (int)env_gu_ks;
    args.ksplit = ks;
    const int ti = (int)a.t_gate_up;
    const bool gu_dedup = gu_dedup_env >= 0
        ? (gu_dedup_env != 0)
        : ((a.t_gate_up == QType::IQ1_S || a.t_gate_up == QType::IQ2_XXS || a.t_gate_up == QType::IQ2_S ||
            a.t_gate_up == QType::IQ3_XXS || a.t_gate_up == QType::IQ3_S || a.t_gate_up == QType::Q1_0 ||
            a.t_gate_up == QType::Q3_K || a.t_gate_up == QType::Q4_K ||
            a.t_gate_up == QType::MXFP4) && n >= 2);
    if (gu_dedup) {
      // Dispatch A: nu==1 fast path (NR=2, rsg=4 -> 8 rows/TG)
      const int nr1 = 2, rsg1 = 4, rpt1 = nr1 * rsg1;
      args.tiles = (kExpertInter + rpt1 - 1) / rpt1;
      void* p1 = (ti >= 0 && ti < 48) ? pso_guru1[ti] : nullptr;
      if (!p1) {
        p1 = quant_pipeline(a.t_gate_up, std::string("q_moe_gu_t_r_u1_") + r_gu + "_r2");
        if (ti >= 0 && ti < 48) pso_guru1[ti] = p1;
      }
      e.set_pipeline(p1);
      e.set_buffer(0, a.x); e.set_buffer(1, a.scratch); e.set_value(2, args);
      e.set_buffer(3, a.weights); e.set_buffer(4, uniq_table);
      e.set_threadgroup_memory(0, sizeof(float) * rpt1 * 2 * ks);
      if (ind_buf) e.dispatch_indirect(ind_buf, 0, 32 * rsg1 * ks);
      else e.dispatch_groups(args.tiles * n * a.n_routed, 1, 1, 32 * rsg1 * ks);
      if (gu_u2_mode > 0 && ind_buf) {
        // Dispatch B1: specialized branchless nu==2 path
        const int nr2 = gu_u2_mode == 2 ? 2 : 1, rsg2 = gu_u2_mode == 2 ? 4 : 8, rpt2 = nr2 * rsg2;
        args.tiles = (kExpertInter + rpt2 - 1) / rpt2;
        void* p2 = (ti >= 0 && ti < 48) ? pso_guru2[ti][nr2] : nullptr;
        if (!p2) {
          p2 = quant_pipeline(a.t_gate_up, std::string("q_moe_gu_t_r_u2_") + r_gu + "_r" + std::to_string(nr2));
          if (ti >= 0 && ti < 48) pso_guru2[ti][nr2] = p2;
        }
        e.set_pipeline(p2);
        e.set_buffer(0, a.x); e.set_buffer(1, a.scratch); e.set_value(2, args);
        e.set_buffer(3, a.weights);
        e.set_buffer(4, uniq_table.sub(72 * sizeof(UniqueGuDesc), 24 * sizeof(UniqueGuDesc)));
        e.set_threadgroup_memory(0, sizeof(float) * rpt2 * 2 * ks);
        e.dispatch_indirect(ind_buf, 24, 32 * rsg2 * ks);
        // Dispatch B2: nu>=3 dedup path (0 TGs at n==2!)
        if (n >= 3) {
          const int nrM = 1, rsgM = 8, rptM = nrM * rsgM;
          args.tiles = (kExpertInter + rptM - 1) / rptM;
          void* pM = (ti >= 0 && ti < 48) ? pso_guruM[ti] : nullptr;
          if (!pM) {
            pM = quant_pipeline(a.t_gate_up, std::string("q_moe_gu_t_r_uM_") + r_gu + "_r1");
            if (ti >= 0 && ti < 48) pso_guruM[ti] = pM;
          }
          e.set_pipeline(pM);
          e.set_buffer(0, a.x); e.set_buffer(1, a.scratch); e.set_value(2, args);
          e.set_buffer(3, a.weights);
          e.set_buffer(4, uniq_table.sub(96 * sizeof(UniqueGuDesc), 16 * sizeof(UniqueGuDesc)));
          e.set_threadgroup_memory(0, sizeof(float) * rptM * 2 * ks);
          e.dispatch_indirect(ind_buf, 36, 32 * rsgM * ks);
        }
      } else {
        // Dispatch B (concurrent, disjoint h rows): nu>=2 dedup path (NR=1, rsg=8 -> 8 rows/TG)
        const int nrM = 1, rsgM = 8, rptM = nrM * rsgM;
        args.tiles = (kExpertInter + rptM - 1) / rptM;
        void* pM = (ti >= 0 && ti < 48) ? pso_guruM[ti] : nullptr;
        if (!pM) {
          pM = quant_pipeline(a.t_gate_up, std::string("q_moe_gu_t_r_uM_") + r_gu + "_r1");
          if (ti >= 0 && ti < 48) pso_guruM[ti] = pM;
        }
        e.set_pipeline(pM);
        e.set_buffer(0, a.x); e.set_buffer(1, a.scratch); e.set_value(2, args);
        e.set_buffer(3, a.weights);
        e.set_buffer(4, ind_buf ? uniq_table.sub(48 * sizeof(UniqueGuDesc), 24 * sizeof(UniqueGuDesc)) : uniq_table);
        e.set_threadgroup_memory(0, sizeof(float) * rptM * 2 * ks);
        if (ind_buf) e.dispatch_indirect(ind_buf, 12, 32 * rsgM * ks);
        else e.dispatch_groups(args.tiles * n * a.n_routed, 1, 1, 32 * rsgM * ks);
      }
    } else {
      const int nr = 2, rsg = 4, rows_per_tg = nr * rsg;
      args.tiles = (kExpertInter + rows_per_tg - 1) / rows_per_tg;
      void* p = (ti >= 0 && ti < 48) ? pso_gur[ti] : nullptr;
      if (!p) {
        p = quant_pipeline(a.t_gate_up, std::string("q_moe_gu_t_r_2d_") + r_gu + "_r2");
        if (ti >= 0 && ti < 48) pso_gur[ti] = p;
      }
      e.set_pipeline(p);
      e.set_buffer(0, a.x); e.set_buffer(1, a.scratch); e.set_value(2, args);
      e.set_buffer(3, a.weights); e.set_buffer(4, ptr_table);
      e.set_threadgroup_memory(0, sizeof(float) * rows_per_tg * 2 * ks);
      e.dispatch_groups(n, args.tiles * a.n_routed, 1, 32 * rsg * ks);
    }
  }
  if (part == 0) e.barrier();
  // 2) Batched 2D-grid routed down: grid = (tiles, n, 1), exact same u-interleaved loop as n=1.
  if (part == 0 || part == 2) {
    const int nr = a.d_nr > 0 ? a.d_nr : (int)env_d_nr;
    const int nr_use = (nr == 2 || nr == 4) ? nr : 4;
    const int ks = (int)env_d_ks, rsg = a.d_rsg > 0 ? a.d_rsg : (int)env_d_rsg;
    const int rows_per_tg = nr_use * rsg;
    args.ksplit = ks;
    const int ti = (int)a.t_down;
    void* p = (ti >= 0 && ti < 48) ? pso_dr[ti][nr_use] : nullptr;
    if (!p) {
      p = quant_pipeline(a.t_down, std::string("q_moe_down_t_r_b_") + r_d + "_r" + std::to_string(nr_use));
      if (ti >= 0 && ti < 48) pso_dr[ti][nr_use] = p;
    }
    e.set_pipeline(p);
    e.set_buffer(0, a.scratch); e.set_buffer(1, a.y); e.set_value(2, args); e.set_buffer(4, ptr_table);
    e.set_threadgroup_memory(0, sizeof(float) * rows_per_tg * ks);
    e.dispatch_groups(n, (kExpertDim + rows_per_tg - 1) / rows_per_tg, 1, 32 * rsg * ks);
  }
}

// ---------------------------------------------------------------- MoE prefill
namespace {
constexpr int kMoeTN = 64;
int moe_tm() { static const int v = (int)env_int("MACSEEK_MOEP_TM", 64); return v; }
// MoE prefill kernel family: 0 = threadgroup dequant tiles (q_moe_mm_*), 1 = per-simdgroup register dequant (q_moe_r*)
int moe_env_path() { static const int v = (int)env_int("MACSEEK_MOEP_PATH", 1); return v; }
// Startup cooperative-tensor layout probe: 1 = probe once and fall back to path 0 on mismatch (default), 0 = skip probe
bool moe_layout_check_enabled() { static const bool v = env_int("MACSEEK_MOEP_LAYOUT_CHECK", 1) != 0; return v; }
struct MoeRKern { int tm, tn, tk, nsg; };
// shared expert through pre-dequantized half weights + dense GEMMs (1, default) or the grouped kernels (0)
bool moe_shared_dense() { static const bool v = env_int("MACSEEK_MOEP_SHDENSE", 1) != 0; return v; }
// optimized register-path QDeqq (2 KB TG-staged IQ2_S, vectorized loads, 4 specializations) and TK=64 down (0 = baseline default, 1 = opt-in)
bool moe_deqq_opt() { static const bool v = env_int("MACSEEK_MOEP_DEQQ_OPT", 0) != 0; return v; }
// register-path launch shapes (bench_qmatmul --real), "TMxTNkTKsNSG" ("0" = class off). Token-tile classes of 64, 48,
// 32 and 16 tokens: an expert with m tokens gets ceil(m/64) tiles (one weight dequantization per tile), full 64-token
// tiles plus the smallest class that holds the remainder (tensor work padded to 16 rows). Defaults per routed type
// (IQ2_XXS dequant needs more registers: K step 32).
constexpr int kMoeTileCls = 4;
bool parse_moe_rk(std::string_view sv, MoeRKern& out) {
  int tm = 0, tn = 0, tk = 0, nsg = 0;
  if (!parse_int(sv, tm) || !consume_literal(sv, "x") || !parse_int(sv, tn) ||
      !consume_literal(sv, "k") || !parse_int(sv, tk) ||
      !consume_literal(sv, "s") || !parse_int(sv, nsg)) {
    return false;
  }
  skip_ws(sv);
  if (!sv.empty()) return false;
  out = MoeRKern{tm, tn, tk, nsg};
  return true;
}
MoeRKern moe_rk(QType t, bool down, int cls) {
  static const char* envs[2][kMoeTileCls] = {
      {"MACSEEK_MOEP_RGU64", "MACSEEK_MOEP_RGU48", "MACSEEK_MOEP_RGU", "MACSEEK_MOEP_RGU16"},
      {"MACSEEK_MOEP_RD64", "MACSEEK_MOEP_RD48", "MACSEEK_MOEP_RD", "MACSEEK_MOEP_RD16"}};
  const int tk_gu = (t == QType::IQ1_S || t == QType::IQ1_M || t == QType::Q1_0) ? 64 : 32;
  const int tk_dn = (moe_deqq_opt() && (t == QType::IQ1_S || t == QType::IQ1_M || t == QType::Q1_0)) ? 64 : 32;
  static const MoeRKern dg[kMoeTileCls] = {{64, 16, 0, 4}, {48, 16, 0, 4}, {32, 32, 0, 4}, {16, 32, 0, 4}};
  static const MoeRKern dd[kMoeTileCls] = {{64, 32, 0, 4}, {48, 32, 0, 4}, {32, 64, 0, 4}, {16, 64, 0, 4}};
  MoeRKern d = down ? dd[cls] : dg[cls];
  if (d.tm) d.tk = down ? tk_dn : tk_gu;
  std::string v = env_str(envs[down][cls], "");
  if (v == "0") return MoeRKern{0, 0, 0, 0};
  if (!v.empty()) parse_moe_rk(v, d);
  return d;
}
struct QMoePArgs { uint32_t n, total, dim, inter, rb_gu, rb_d, k_per_token; };
// device copy of the IQ grid tables for the register-path kernels (QMoeTbl in quant_moe_prefill.metal):
//   MACSEEK_MOEP_DEQQ_OPT=1 (52 KB): IQ1_S (8192 uint) | IQ2_XXS (1024) | IQ2_XS (2048) | IQ2_S 2-bit packed (512) |
//                                    IQ3_XXS (512) | IQ3_S (1024).
//   MACSEEK_MOEP_DEQQ_OPT=0 (66 KB): IQ1_S (8192 uint) | IQ2_XXS (1024) | IQ2_XS (2048) | IQ2_S half (4096) |
//                                    IQ3_XXS (512) | IQ3_S (1024).
const Buffer& moe_tables() {
  static const Buffer b = [] {
    static const uint32_t g1[] = {Q_IQ1S_GRID_HALF_VALUES}, g2[] = {Q_IQ2XXS_GRID_HALF_VALUES},
                          g2x[] = {Q_IQ2XS_GRID_HALF_VALUES}, g2s[] = {Q_IQ2S_GRID_HALF_VALUES},
                          g3xxs[] = {Q_IQ3XXS_GRID_HALF_VALUES}, g3s[] = {Q_IQ3S_GRID_HALF_VALUES};
    static_assert(sizeof(g1) == 8192 * 4 && sizeof(g2) == 1024 * 4 && sizeof(g2x) == 2048 * 4 &&
                      sizeof(g2s) == 4096 * 4 && sizeof(g3xxs) == 512 * 4 && sizeof(g3s) == 1024 * 4,
                  "grid table sizes");
    const bool opt = moe_deqq_opt();
    uint8_t g2s_p[2048];
    if (opt) {
      auto code2 = [](uint16_t h) -> uint8_t {
        if (h == 0x4800u) return 0u;  // 8.0h
        if (h == 0x4e40u) return 1u;  // 25.0h
        return 2u;                    // 43.0h (0x5160u)
      };
      for (size_t i = 0; i < 2048; i++) {
        const uint32_t lo = g2s[2 * i], hi = g2s[2 * i + 1];
        g2s_p[i] = (uint8_t)(code2(lo & 0xFFFFu) | (code2(lo >> 16) << 2) |
                             (code2(hi & 0xFFFFu) << 4) | (code2(hi >> 16) << 6));
      }
    }
    const size_t g2s_bytes = opt ? sizeof(g2s_p) : sizeof(g2s);
    Buffer t = Device::get().alloc(sizeof(g1) + sizeof(g2) + sizeof(g2x) + g2s_bytes + sizeof(g3xxs) + sizeof(g3s),
                                   "quant.moe.tbl");
    uint8_t* p = (uint8_t*)t.cpu();
    auto cp = [&](const void* src, size_t n) { memcpy(p, src, n); p += n; };
    cp(g1, sizeof(g1)); cp(g2, sizeof(g2)); cp(g2x, sizeof(g2x));
    if (opt) cp(g2s_p, sizeof(g2s_p)); else cp(g2s, sizeof(g2s));
    cp(g3xxs, sizeof(g3xxs)); cp(g3s, sizeof(g3s));
    return t;
  }();
  return b;
}
size_t moe_header_bytes(int total, int n, int n_exp) {
  const size_t tiles = (size_t)n_exp + total / 16 + n / 16 + 4;  // token tiles of >= 16
  return align256(24 * (size_t)(n_exp + 1) + 4 * (size_t)(n_exp + 2) + 8 * tiles);
}
std::atomic<int> g_moe_layout_mismatches{-1};
std::mutex g_moe_layout_mu;

MoeLayoutProbe encode_moe_prefill_layout_probe_impl(Enc& e, bool respect_env_path) {
  if (g_moe_layout_mismatches.load(std::memory_order_acquire) >= 0) return {};
  if (respect_env_path && (moe_env_path() != 1 || !moe_layout_check_enabled())) return {};
  auto& d = Device::get();
  MoeLayoutProbe p;
  p.x = d.alloc(64 * 64 * 2, "quant.chk");
  p.z = d.alloc(64 * 64 * 4, "quant.chk");
  p.r = d.alloc(32 * 4, "quant.chk");
  e.set_pipeline("q_moe_layout_check");
  e.set_buffer(0, p.x);
  e.set_buffer(1, p.z);
  e.set_buffer(2, p.r);
  e.dispatch_groups(1, 1, 1, 32);
  p.active = true;
  return p;
}

int probe_moe_prefill_layout_mismatches() {
  int cached = g_moe_layout_mismatches.load(std::memory_order_acquire);
  if (cached >= 0) return cached;
  std::lock_guard<std::mutex> g(g_moe_layout_mu);
  cached = g_moe_layout_mismatches.load(std::memory_order_acquire);
  if (cached >= 0) return cached;
  MoeLayoutProbe p;
  {
    Enc e;
    p = encode_moe_prefill_layout_probe_impl(e, false);
    if (p.active) e.wait();
    else e.discard();
  }
  finish_moe_prefill_layout_probe(p);
  cached = g_moe_layout_mismatches.load(std::memory_order_acquire);
  return cached >= 0 ? cached : 0;
}
}  // namespace

MoeLayoutProbe encode_moe_prefill_layout_probe(Enc& e) {
  return encode_moe_prefill_layout_probe_impl(e, true);
}

void finish_moe_prefill_layout_probe(MoeLayoutProbe& p) {
  if (!p.active) return;
  auto& d = Device::get();
  int mismatches = 0;
  for (int i = 0; i < 32; i++) mismatches += ((const int*)p.r.cpu())[i];
  if (mismatches)
    fprintf(stderr,
            "quant: moe_prefill cooperative-tensor layout differs from the assumed one (%d); using the TG-memory path\n",
            mismatches);
  d.release(p.x);
  d.release(p.z);
  d.release(p.r);
  p.active = false;
  g_moe_layout_mismatches.store(mismatches, std::memory_order_release);
}

size_t moe_prefill_scratch_bytes(int total, int n, int n_exp) {
  const size_t rows = (size_t)total + n;
  return moe_header_bytes(total, n, n_exp) + align256(rows * kExpertDim * 2) + align256(rows * kExpertInter * 2) +
         align256(rows * kExpertDim * 4) + (size_t)3 * kExpertInter * kExpertDim * 2;  // + shared expert gate|up|down half
}

bool moe_prefill_layout_ok() {
  return select_moe_prefill_path(-1, moe_env_path(), moe_layout_check_enabled(),
                                 probe_moe_prefill_layout_mismatches) == 1;
}

void encode_moe_prefill(Enc& e, const MoePrefillArgs& a) {
  const int n = a.n_tokens, ne = a.n_exp;
  if (n <= 0) return;
  const int total = ne > 0 ? a.offs[ne] : 0;
  const char* k_gu = ne > 0 ? moe_routed_name(a.t_gate_up) : "iq1_s";
  const char* k_d = ne > 0 ? moe_routed_name(a.t_down) : "iq1_s";
  const char* k_s = a.has_shared ? moe_shared_name(a.t_shared) : "q6_k";
  if (!k_gu) die("moe_prefill gate_up", a.t_gate_up, 0, 0);
  if (!k_d) die("moe_prefill down", a.t_down, 0, 0);
  if (!k_s) die("moe_prefill shared", a.t_shared, 0, 0);
  if (a.scratch.size < moe_prefill_scratch_bytes(total, n, ne)) die("moe_prefill scratch too small", a.t_gate_up, total, n);
  // ---- host-written header: expert pointer table, offsets, tile tables
  uint8_t* hdr = (uint8_t*)a.scratch.cpu();
  const size_t hbytes = moe_header_bytes(total, n, ne);
  uint64_t* ptrs = (uint64_t*)hdr;
  uint32_t* offs = (uint32_t*)(hdr + 24 * (ne + 1));
  uint32_t* tiles = (uint32_t*)(hdr + 24 * (ne + 1) + 4 * (ne + 2));  // uint2 {expert, first token}
  std::unordered_set<void*> bufs;
  auto addr = [&](const Buffer& b) -> uint64_t {
    bufs.insert(b.buf);
    return [(__bridge id<MTLBuffer>)b.buf gpuAddress] + b.off;
  };
  for (int j = 0; j < ne; j++) {
    ptrs[3 * j] = addr(a.slots[j].gate); ptrs[3 * j + 1] = addr(a.slots[j].up); ptrs[3 * j + 2] = addr(a.slots[j].down);
    offs[j] = (uint32_t)a.offs[j];
  }
  offs[ne] = (uint32_t)total;
  offs[ne + 1] = (uint32_t)(total + n);
  if (a.has_shared) { ptrs[3 * ne] = addr(a.shared.gate); ptrs[3 * ne + 1] = addr(a.shared.up); ptrs[3 * ne + 2] = addr(a.shared.down); }
  int path = select_moe_prefill_path(a.path, moe_env_path(), moe_layout_check_enabled(),
                                     probe_moe_prefill_layout_mismatches);
  // routed tile classes; kernels for gate/up use a.t_gate_up's shapes, down a.t_down's
  MoeRKern kg[kMoeTileCls], kd[kMoeTileCls];
  int cls_tm[kMoeTileCls];  // token-tile size per class (0 = off)
  for (int c = 0; c < kMoeTileCls; c++) {
    kg[c] = moe_rk(a.t_gate_up, false, c); kd[c] = moe_rk(a.t_down, true, c);
    if (path == 1 && ((kg[c].tm == 0) != (kd[c].tm == 0) || kg[c].tm != kd[c].tm))
      die("moe_prefill: gate/up and down token tiles differ", a.t_gate_up, kg[c].tm, kd[c].tm);
    cls_tm[c] = kg[c].tm;
  }
  constexpr int kMid = 2;  // the 32-token class (always on; also the shared expert's tiles on the grouped path)
  if (path == 1 && kg[kMid].tm == 0) die("moe_prefill: MACSEEK_MOEP_RGU/_RD cannot be 0", a.t_gate_up, 0, 0);
  const int tm = path == 1 ? kg[kMid].tm : moe_tm();
  const bool sh_dense = a.has_shared && (a.shared_dense >= 0 ? a.shared_dense != 0 : moe_shared_dense());
  // tile tables: [class 0..3 routed | shared (grouped-kernel shared expert only)], uint2 {expert, first token}
  std::vector<uint32_t> tl[kMoeTileCls + 1];
  int tmax = tm, cmax = kMid;
  if (path == 1) for (int c = 0; c < kMoeTileCls; c++) if (cls_tm[c] > tmax) { tmax = cls_tm[c]; cmax = c; }
  for (int j = 0; j < ne; j++) {
    const int cnt = a.offs[j + 1] - a.offs[j];
    int t0 = 0;
    if (path != 1) {
      for (; t0 < cnt; t0 += tm) { tl[kMid].push_back(j); tl[kMid].push_back(t0); }
      continue;
    }
    for (; cnt - t0 > tmax; t0 += tmax) { tl[cmax].push_back(j); tl[cmax].push_back(t0); }
    int best = cmax;  // smallest enabled class holding the remainder
    for (int c = 0; c < kMoeTileCls; c++) if (cls_tm[c] > 0 && cls_tm[c] >= cnt - t0 && cls_tm[c] < cls_tm[best]) best = c;
    tl[best].push_back(j); tl[best].push_back(t0);
  }
  if (a.has_shared && !sh_dense)
    for (int t0 = 0; t0 < n; t0 += tm) { tl[kMoeTileCls].push_back(ne); tl[kMoeTileCls].push_back(t0); }
  int ntl[kMoeTileCls + 1];
  size_t toff[kMoeTileCls + 1], tw = 0;
  for (int c = 0; c <= kMoeTileCls; c++) {
    ntl[c] = (int)tl[c].size() / 2;
    memcpy(tiles + tw, tl[c].data(), tl[c].size() * 4);
    toff[c] = tw * 4; tw += tl[c].size();
  }
  const size_t rows = (size_t)total + n;
  const Buffer s_hdr = a.scratch.sub(0, hbytes);
  const Buffer s_xg = a.scratch.sub(hbytes, rows * kExpertDim * 2);
  const size_t off_h = hbytes + align256(rows * kExpertDim * 2);
  const Buffer s_h = a.scratch.sub(off_h, rows * kExpertInter * 2);
  const size_t off_z = off_h + align256(rows * kExpertInter * 2);
  const Buffer s_z = a.scratch.sub(off_z, rows * kExpertDim * 4);
  const size_t off_w16 = off_z + align256(rows * kExpertDim * 4);
  const Buffer s_w16 = a.scratch.sub(off_w16, (size_t)3 * kExpertInter * kExpertDim * 2);
  auto deq16 = [&](QType t, const Buffer& W, int r, int c, size_t dst_off) {  // whole matrix -> half in s_w16
    uint32_t d[4] = {(uint32_t)r, (uint32_t)c, (uint32_t)row_bytes(t, c), 0};
    e.set_pipeline(quant_pipeline(t, std::string("q_deq_f16_") + kname(t)));
    e.set_buffer(0, W); e.set_buffer(1, s_w16.sub(dst_off, (size_t)r * c * 2)); e.set_bytes(2, d, 16);
    e.dispatch_threads(c / gpu_epl(t), r, 1, 64, 1);
  };
  const Buffer b_ptrs = s_hdr;
  const Buffer b_offs = a.scratch.sub(24 * (ne + 1), 4 * (ne + 2));
  const size_t off_t = 24 * (ne + 1) + 4 * (ne + 2);
  Buffer b_tl[kMoeTileCls + 1];
  for (int c = 0; c <= kMoeTileCls; c++) b_tl[c] = a.scratch.sub(off_t + toff[c], 8 * (size_t)std::max(ntl[c], 1));
  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)e.encoder();
  for (void* b : bufs) [enc useResource:(__bridge id<MTLBuffer>)b usage:MTLResourceUsageRead];

  // PROFILING ONLY (wrong output): MACSEEK_MOEP_SKIP bit mask 1 gather, 2 routed gu, 4 shared gu, 8 routed down,
  // 16 shared down, 32 reduce, 64 << c: routed tile class c
  static const int skip = (int)env_int("MACSEEK_MOEP_SKIP", 0);
  QMoePArgs args{(uint32_t)n, (uint32_t)total, (uint32_t)kExpertDim, (uint32_t)kExpertInter, 0, 0, (uint32_t)a.k_per_token};
  // 1) gather + convert (+ shared gate/up -> half)
  if (!(skip & 1)) {
    e.set_pipeline("q_moe_gather");
    e.set_buffer(0, a.X); e.set_buffer(1, s_xg); e.set_buffer(2, a.tok.buf ? a.tok : a.scratch); e.set_value(3, args);
    e.dispatch_threads(kExpertDim / 4, (uint32_t)(a.has_shared ? rows : total), 1, 64, 1);
  }
  if (sh_dense && !(skip & 4)) {
    deq16(a.t_shared, a.shared.gate, kExpertInter, kExpertDim, 0);
    deq16(a.t_shared, a.shared.up, kExpertInter, kExpertDim, (size_t)kExpertInter * kExpertDim * 2);
  }
  e.barrier();
  const bool deqq_opt = moe_deqq_opt();
  auto moe_has_base = [](QType t) {
    return t == QType::IQ2_S || t == QType::IQ3_XXS || t == QType::IQ3_S || t == QType::Q1_0 ||
           t == QType::MXFP4 || t == QType::Q4_K || t == QType::Q3_K || t == QType::Q2_K;
  };
  auto moe_tg_bytes = [&](QType t) -> size_t {
    if (t == QType::IQ3_XXS) return 2048;
    if (t == QType::IQ2_S) return deqq_opt ? 2048 : 16;
    if (t == QType::IQ2_XXS || t == QType::IQ3_S) return 4096;
    if (t == QType::IQ2_XS) return 8192;
    return 16;
  };
  auto rname = [&](const char* kind, const char* kn, QType t, const MoeRKern& k) {
    std::string s = std::string(kind) + kn + "_" + std::to_string(k.tm) + "x" + std::to_string(k.tn) + "k" +
                    std::to_string(k.tk) + "s" + std::to_string(k.nsg);
    if (!deqq_opt && moe_has_base(t)) s += "_base";
    return s;
  };
  // 2) gate + up + swiglu -> H (all dispatches of a phase run concurrently)
  auto gu = [&](const char* kn, QType t, const Buffer& tl, int nt, const MoeRKern& k) {
    if (nt == 0) return;
    QMoePArgs ar = args; ar.rb_gu = (uint32_t)row_bytes(t, kExpertDim);
    e.set_buffer(0, s_xg); e.set_buffer(1, s_h); e.set_value(2, ar); e.set_buffer(3, a.wt.buf ? a.wt : a.scratch);
    e.set_buffer(4, b_ptrs); e.set_buffer(5, b_offs); e.set_buffer(6, tl);
    if (path == 1) {
      e.set_buffer(7, moe_tables());
      e.set_threadgroup_memory(0, moe_tg_bytes(t));
      e.set_pipeline(rname("q_moe_rgu_", kn, t, k).c_str());
      const int per_tg = k.tn * k.nsg;
      e.dispatch_groups((kExpertInter + per_tg - 1) / per_tg, nt, 1, 32 * k.nsg);
    } else {
      e.set_pipeline(quant_pipeline(t, std::string("q_moe_mm_gu_") + kn + "_m" + std::to_string(tm)));
      e.set_threadgroup_memory(0, 2 * 2 * kMoeTN * 128);
      e.dispatch_groups(kExpertInter / kMoeTN, nt, 1, 128);
    }
  };
  if (!(skip & 2))
    for (int c = 0; c < kMoeTileCls; c++) if (!(skip & (64 << c))) gu(k_gu, a.t_gate_up, b_tl[c], ntl[c], kg[c]);
  if (!(skip & 4)) {
    if (sh_dense) {
      e.set_pipeline("q_moe_dgu");
      e.set_buffer(0, s_xg); e.set_buffer(1, s_h); e.set_value(2, args); e.set_buffer(3, s_w16);
      e.dispatch_groups(kExpertInter / 64, (n + 63) / 64, 1, 128);
    } else {
      gu(k_s, a.t_shared, b_tl[kMoeTileCls], ntl[kMoeTileCls], moe_rk(a.t_shared, false, kMid));
    }
  }
  if (sh_dense && !(skip & 16))
    deq16(a.t_shared, a.shared.down, kExpertDim, kExpertInter, (size_t)2 * kExpertInter * kExpertDim * 2);
  e.barrier();
  // 3) down -> Z
  auto dn = [&](const char* kn, QType t, const Buffer& tl, int nt, const MoeRKern& k) {
    if (nt == 0) return;
    QMoePArgs ar = args; ar.rb_d = (uint32_t)row_bytes(t, kExpertInter);
    e.set_buffer(0, s_h); e.set_buffer(1, s_z); e.set_value(2, ar);
    e.set_buffer(4, b_ptrs); e.set_buffer(5, b_offs); e.set_buffer(6, tl);
    if (path == 1) {
      e.set_buffer(7, moe_tables());
      e.set_threadgroup_memory(0, moe_tg_bytes(t));
      e.set_pipeline(rname("q_moe_rdown_", kn, t, k).c_str());
      const int per_tg = k.tn * k.nsg;
      e.dispatch_groups((kExpertDim + per_tg - 1) / per_tg, nt, 1, 32 * k.nsg);
    } else {
      e.set_pipeline(quant_pipeline(t, std::string("q_moe_mm_down_") + kn + "_m" + std::to_string(tm)));
      e.set_threadgroup_memory(0, 2 * 2 * kMoeTN * 128);
      e.dispatch_groups(kExpertDim / kMoeTN, nt, 1, 128);
    }
  };
  if (!(skip & 8))
    for (int c = 0; c < kMoeTileCls; c++) if (!(skip & (64 << c))) dn(k_d, a.t_down, b_tl[c], ntl[c], kd[c]);
  if (sh_dense) {  // shared down was dequantized into W16 slot 2 during phase 2; run concurrently with routed down
    if (!(skip & 16)) {
      QMmArgs mm{(uint32_t)n, (uint32_t)kExpertDim, (uint32_t)kExpertInter, (uint32_t)(kExpertInter * 2),
                 (uint32_t)kExpertInter, (uint32_t)kExpertDim, 0u, 0u};
      e.set_pipeline("q_mm_f16_64x128");
      e.set_buffer(0, s_w16.sub((size_t)2 * kExpertInter * kExpertDim * 2, (size_t)kExpertDim * kExpertInter * 2));
      e.set_buffer(1, s_h.sub((size_t)total * kExpertInter * 2, (size_t)n * kExpertInter * 2));
      e.set_buffer(2, s_z.sub((size_t)total * kExpertDim * 4, (size_t)n * kExpertDim * 4));
      e.set_value(3, mm);
      e.dispatch_groups(kExpertDim / 128, (n + 63) / 64, 1, 128);
    }
  } else if (!(skip & 16)) {
    dn(k_s, a.t_shared, b_tl[kMoeTileCls], ntl[kMoeTileCls], moe_rk(a.t_shared, true, kMid));
  }
  e.barrier();
  // 4) deterministic reduction into Y
  if (skip & 32) return;
  uint32_t rflags = (a.has_shared ? 1u : 0u) | (a.overwrite ? 2u : 0u);
  e.set_pipeline("q_moe_reduce");
  e.set_buffer(0, s_z); e.set_buffer(1, a.Y); e.set_value(2, args);
  e.set_buffer(3, a.slot_of.buf ? a.slot_of : a.scratch); e.set_value(4, rflags);
  e.dispatch_threads(kExpertDim / 4, n, 1, 64, 1);
}

}  // namespace ms::q
