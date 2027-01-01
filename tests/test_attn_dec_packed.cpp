// Portable CPU reference tests for 8-row staged <= 16 KiB threadgroup SRAM decode/verify sparse attention kernels
// (attn_sparse_h8_packed, attn_sparse_lc_h8_packed, attn_sparse_lc_h8_n_packed), threadgroup SRAM budget,
// MACSEEK_ATTN_DEC_PACKED option parsing, and 0-ULP bitwise parity against the 16-row baseline schedule.
#include "kernels/attn.hpp"
#include "ref/attn_ref.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <string>
#include <vector>

static int g_fails = 0;
#define CHECK(cond, ...)                                                                        \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      g_fails++;                                                                                \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                      \
      fprintf(stderr, __VA_ARGS__);                                                             \
      fprintf(stderr, "\n");                                                                    \
    }                                                                                           \
  } while (0)

namespace {

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* val) : name_(name) {
    if (const char* cur = std::getenv(name)) prev_ = std::string(cur);
    if (val) setenv(name, val, 1);
    else unsetenv(name);
  }
  ~ScopedEnv() {
    if (prev_) setenv(name_.c_str(), prev_->c_str(), 1);
    else unsetenv(name_.c_str());
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  std::string name_;
  std::optional<std::string> prev_;
};

// Mirror of MSL threadgroup allocations in src/kernels/attn_sparse.metal for HT = 1, NSG = 4, ATTN_LDK = 520.
constexpr int kAttnLdk = 520;
constexpr int kHt = 1;
constexpr int kNsg = 4;
constexpr int kHg = 8 * kHt;
constexpr int kNt = 32 * kNsg;
constexpr int kDps = ms::attn::kD / kNsg;
constexpr int kKt = kDps / 8;

struct AttnSparseH8BaselineTgMirror {
  uint16_t Ks[16 * kAttnLdk];
  float Sp[kNsg * kHg * 16];
  uint16_t Ps[kHg * 16];
  float As[kHg];
  float Ms[kHg];
  float Ls[kHg];
  int32_t vflag[16];
};
struct AttnSparseLcH8BaselineTgMirror {
  uint16_t Ks[16 * kAttnLdk];
  float Sp[kNsg * kHg * 16];
  uint16_t Ps[kHg * 16];
  float As[kHg];
  float Ms[kHg];
  float Ls[kHg];
  int32_t vflag[16];
  uint32_t flag;
};
static_assert(sizeof(AttnSparseH8BaselineTgMirror) == 19104, "baseline h8 TG SRAM must be 19,104 B");
static_assert(sizeof(AttnSparseLcH8BaselineTgMirror) == 19108, "baseline lc_h8 TG SRAM must be 19,108 B");
static_assert(sizeof(AttnSparseH8BaselineTgMirror) > 16384, "baseline h8 exceeds 16 KiB 2-TG/core threshold");

struct AttnSparseH8PackedTgMirror {
  uint16_t Ks[8 * kAttnLdk];
  float Sp[kNsg * kHg * 16];
  uint16_t Ps[kHg * 16];
  float As[kHg];
  float Ms[kHg];
  float Ls[kHg];
  int32_t vflag[16];
};
struct AttnSparseLcH8PackedTgMirror {
  uint16_t Ks[8 * kAttnLdk];
  float Sp[kNsg * kHg * 16];
  uint16_t Ps[kHg * 16];
  float As[kHg];
  float Ms[kHg];
  float Ls[kHg];
  int32_t vflag[16];
  uint32_t flag;
};
static_assert(sizeof(AttnSparseH8PackedTgMirror) == 10784, "packed h8 TG SRAM must be 10,784 B");
static_assert(sizeof(AttnSparseLcH8PackedTgMirror) == 10788, "packed lc_h8 TG SRAM must be 10,788 B");
static_assert(sizeof(AttnSparseH8PackedTgMirror) <= 16384, "packed h8 must fit within 16 KiB");
static_assert(sizeof(AttnSparseLcH8PackedTgMirror) <= 16384, "packed lc_h8 must fit within 16 KiB");
static_assert(sizeof(AttnSparseLcH8PackedTgMirror) * 3 <= 32768,
              "packed lc_h8 must allow up to 3 resident TGs in 32 KiB per-core SRAM");
static_assert((kAttnLdk * 2) % 16 == 0, "Ks row stride must be 16-byte aligned for uint4 vector stores");

struct SparseSimArgs {
  int start;
  int nq;
  int chunk_start;
  int ntop;
  int splits;
  int rows_per_split;
  float scale;
};

const uint16_t* sparse_rowp(const SparseSimArgs& a, int qi, int p, int r, int r_end, const uint16_t* ring,
                            const uint16_t* chunk, const uint16_t* ckv, const int* topk) {
  if (r >= r_end) return nullptr;
  if (r < ms::attn::kWin) {
    const int wp = p - (ms::attn::kWin - 1) + r;
    if (wp < 0) return nullptr;
    return wp >= a.chunk_start ? chunk + (size_t)(wp - a.chunk_start) * ms::attn::kD
                               : ring + (size_t)(wp % ms::attn::kWin) * ms::attn::kD;
  }
  const int id = topk[(size_t)qi * a.ntop + (r - ms::attn::kWin)];
  return id >= 0 ? ckv + (size_t)id * ms::attn::kD : nullptr;
}

struct SparseSimOutputs {
  std::vector<float> out;   // [nq][64][512]
  std::vector<float> part;  // [nq][splits][64][512]
  std::vector<float> ml;    // [nq][splits][64][2]
};

// Simulates attn_sparse_impl (packed=false, 16-row Ks) vs attn_sparse_impl_packed (packed=true, 8-row Ks)
// plus attn_sparse_combine_head when splits > 1.
SparseSimOutputs run_sparse_sim(bool packed, const SparseSimArgs& a, const std::vector<float>& q,
                                const std::vector<uint16_t>& ring, const std::vector<uint16_t>& chunk,
                                const std::vector<uint16_t>& ckv, const std::vector<int>& topk,
                                const std::vector<float>& sinks, const std::vector<float>& tab) {
  const int R = ms::attn::kWin + a.ntop;
  SparseSimOutputs res;
  res.out.assign((size_t)a.nq * ms::attn::kH * ms::attn::kD, 0.0f);
  res.part.assign((size_t)a.nq * a.splits * ms::attn::kH * ms::attn::kD, 0.0f);
  res.ml.assign((size_t)a.nq * a.splits * ms::attn::kH * 2, 0.0f);

  for (int qi = 0; qi < a.nq; qi++) {
    const int p = a.start + qi;
    for (int split = 0; split < a.splits; split++) {
      const int r_begin = split * a.rows_per_split;
      const int r_end = std::min(R, r_begin + a.rows_per_split);
      for (int hgroup = 0; hgroup < ms::attn::kH / kHg; hgroup++) {
        const int h0 = hgroup * kHg;
        // Stage Q (8 heads x 512, RoPE on last 64 dims) into half precision, matching Ks staging.
        std::array<std::array<uint16_t, ms::attn::kD>, kHg> qa{};
        for (int hh = 0; hh < kHg; hh++) {
          const float* qs = q.data() + ((size_t)qi * ms::attn::kH + h0 + hh) * ms::attn::kD;
          for (int d = 0; d < ms::attn::kD - ms::attn::kRD; d++) qa[hh][d] = attnref::f32_to_f16(qs[d]);
          for (int pi = 0; pi < 32; pi++) {
            const int d = (ms::attn::kD - ms::attn::kRD) + 2 * pi;
            const float x0 = qs[d], x1 = qs[d + 1];
            const float cs = tab[(size_t)p * 64 + 2 * pi];
            const float sn = tab[(size_t)p * 64 + 2 * pi + 1];
            qa[hh][d] = attnref::f32_to_f16(x0 * cs - x1 * sn);
            qa[hh][d + 1] = attnref::f32_to_f16(x0 * sn + x1 * cs);
          }
        }

        // Accumulators o[hh][d] initialized to 0.
        std::array<std::array<float, ms::attn::kD>, kHg> o{};
        std::array<float, kHg> m_run;
        std::array<float, kHg> l_run;
        m_run.fill(-INFINITY);
        l_run.fill(0.0f);

        // Staged threadgroup arrays.
        std::array<std::array<uint16_t, ms::attn::kD>, 16> Ks16{};
        std::array<std::array<uint16_t, ms::attn::kD>, 8> Ks8{};
        std::array<int, 16> vflag{};
        // Sp[sg][hh][col]
        std::array<std::array<std::array<float, 16>, kHg>, kNsg> Sp{};
        // Fill Sp with NaN sentinel before each chunk to prove invalid columns never leak into softmax.
        auto poison_sp = [&]() {
          for (auto& sg_arr : Sp)
            for (auto& h_arr : sg_arr) h_arr.fill(NAN);
        };

        auto gather_rows = [&](int r_base, int count, std::array<uint16_t, ms::attn::kD>* dst, int vflag_base,
                               bool write_vflag) {
          for (int rr = 0; rr < count; rr++) {
            const uint16_t* src =
                sparse_rowp(a, qi, p, r_base + rr, r_end, ring.data(), chunk.data(), ckv.data(), topk.data());
            if (write_vflag) vflag[vflag_base + rr] = src != nullptr ? 1 : 0;
            if (src) std::memcpy(dst[rr].data(), src, (size_t)ms::attn::kD * sizeof(uint16_t));
            else dst[rr].fill(0);
          }
        };

        auto qkt_half = [&](const std::array<uint16_t, ms::attn::kD>* ks_src, int rt_dst) {
          for (int sg = 0; sg < kNsg; sg++) {
            for (int hh = 0; hh < kHg; hh++) {
              for (int rr = 0; rr < 8; rr++) {
                float acc = 0.0f;
                for (int kk = 0; kk < kKt; kk++) {
                  const int d0 = sg * kDps + kk * 8;
                  for (int j = 0; j < 8; j++) {
                    acc += attnref::f16_to_f32(qa[hh][d0 + j]) * attnref::f16_to_f32(ks_src[rr][d0 + j]);
                  }
                }
                Sp[sg][hh][rt_dst * 8 + rr] = acc;
              }
            }
          }
        };

        auto pv_half = [&](const std::array<std::array<uint16_t, 16>, kHg>& Ps,
                           const std::array<uint16_t, ms::attn::kD>* ks_src, int rt_src) {
          for (int sg = 0; sg < kNsg; sg++) {
            for (int dt = 0; dt < kKt; dt++) {
              const int d0 = sg * kDps + dt * 8;
              for (int hh = 0; hh < kHg; hh++) {
                for (int j = 0; j < 8; j++) {
                  float acc = o[hh][d0 + j];
                  for (int rr = 0; rr < 8; rr++) {
                    acc += attnref::f16_to_f32(Ps[hh][rt_src * 8 + rr]) * attnref::f16_to_f32(ks_src[rr][d0 + j]);
                  }
                  o[hh][d0 + j] = acc;
                }
              }
            }
          }
        };

        auto run_softmax = [&](std::array<std::array<uint16_t, 16>, kHg>& Ps, std::array<float, kHg>& As) {
          for (int hh = 0; hh < kHg; hh++) {
            float sv[16];
            float mx = -INFINITY;
            for (int col = 0; col < 16; col++) {
              float x = 0.0f;
              for (int g = 0; g < kNsg; g++) x += Sp[g][hh][col];
              sv[col] = vflag[col] ? x * a.scale : -INFINITY;
              mx = std::fmax(mx, sv[col]);
            }
            const float m_new = std::fmax(m_run[hh], mx);
            float alpha = 1.0f;
            float ps = 0.0f;
            float pv[16] = {};
            if (m_new != -INFINITY) {
              alpha = std::exp(m_run[hh] - m_new);
              for (int col = 0; col < 16; col++) {
                pv[col] = std::exp(sv[col] - m_new);
                ps += pv[col];
              }
            }
            l_run[hh] = l_run[hh] * alpha + ps;
            m_run[hh] = m_new;
            for (int col = 0; col < 16; col++) Ps[hh][col] = attnref::f32_to_f16(pv[col]);
            As[hh] = alpha;
          }
        };

        for (int r0 = r_begin; r0 < r_end; r0 += 16) {
          poison_sp();
          if (!packed) {
            gather_rows(r0, 16, Ks16.data(), 0, true);
            int any = 0;
            for (int i = 0; i < 16; i++) any |= vflag[i];
            if (any) {
              qkt_half(Ks16.data(), 0);
              qkt_half(Ks16.data() + 8, 1);
              std::array<std::array<uint16_t, 16>, kHg> Ps{};
              std::array<float, kHg> As{};
              run_softmax(Ps, As);
              for (int hh = 0; hh < kHg; hh++)
                for (int d = 0; d < ms::attn::kD; d++) o[hh][d] *= As[hh];
              pv_half(Ps, Ks16.data(), 0);
              pv_half(Ps, Ks16.data() + 8, 1);
            }
          } else {
            // Packed 8-row staged schedule:
            // 1) Gather rt = 1 -> Ks8, compute sacc1 if any1.
            gather_rows(r0 + 8, 8, Ks8.data(), 8, true);
            int any1 = 0;
            for (int i = 0; i < 8; i++) any1 |= vflag[8 + i];
            if (any1) qkt_half(Ks8.data(), 1);
            // 2) Gather rt = 0 -> Ks8, compute sacc0 if any0.
            gather_rows(r0, 8, Ks8.data(), 0, true);
            int any0 = 0;
            for (int i = 0; i < 8; i++) any0 |= vflag[i];
            if (any0 || any1) {
              if (any0) qkt_half(Ks8.data(), 0);
              std::array<std::array<uint16_t, 16>, kHg> Ps{};
              std::array<float, kHg> As{};
              run_softmax(Ps, As);
              for (int hh = 0; hh < kHg; hh++)
                for (int d = 0; d < ms::attn::kD; d++) o[hh][d] *= As[hh];
              // Reuse rt = 0 already resident in Ks8.
              pv_half(Ps, Ks8.data(), 0);
              // Re-gather rt = 1 only if any1 != 0.
              if (any1) {
                gather_rows(r0 + 8, 8, Ks8.data(), 8, false);
                pv_half(Ps, Ks8.data(), 1);
              }
            }
          }
        }

        // Epilogue
        for (int hh = 0; hh < kHg; hh++) {
          const int hgl = h0 + hh;
          const float mh = m_run[hh], lh = l_run[hh];
          if (a.splits == 1) {
            const float sink = sinks[hgl];
            const float mm = std::fmax(mh, sink);
            const float em = std::exp(mh - mm);
            const float f = em / (lh * em + std::exp(sink - mm));
            float* dst = res.out.data() + ((size_t)qi * ms::attn::kH + hgl) * ms::attn::kD;
            for (int d = 0; d < ms::attn::kD; d++) dst[d] = o[hh][d] * f;
            for (int pi = 0; pi < 32; pi++) {
              const int d = (ms::attn::kD - ms::attn::kRD) + 2 * pi;
              const float x0 = dst[d], x1 = dst[d + 1];
              const float cs = tab[(size_t)p * 64 + 2 * pi];
              const float sn = tab[(size_t)p * 64 + 2 * pi + 1];
              dst[d] = x0 * cs + x1 * sn;
              dst[d + 1] = -x0 * sn + x1 * cs;
            }
          } else {
            float* dst = res.part.data() + (((size_t)qi * a.splits + split) * ms::attn::kH + hgl) * ms::attn::kD;
            std::memcpy(dst, o[hh].data(), (size_t)ms::attn::kD * sizeof(float));
            res.ml[(((size_t)qi * a.splits + split) * ms::attn::kH + hgl) * 2 + 0] = mh;
            res.ml[(((size_t)qi * a.splits + split) * ms::attn::kH + hgl) * 2 + 1] = lh;
          }
        }
      }
    }

    // Multi-split combine (mirrors attn_sparse_combine_head)
    if (a.splits > 1) {
      for (int h = 0; h < ms::attn::kH; h++) {
        const float sink = sinks[h];
        float M = sink;
        for (int s = 0; s < a.splits; s++) {
          M = std::fmax(M, res.ml[(((size_t)qi * a.splits + s) * ms::attn::kH + h) * 2 + 0]);
        }
        float L = std::exp(sink - M);
        std::array<float, ms::attn::kD> acc{};
        for (int s = 0; s < a.splits; s++) {
          const float mx = res.ml[(((size_t)qi * a.splits + s) * ms::attn::kH + h) * 2 + 0];
          const float ly = res.ml[(((size_t)qi * a.splits + s) * ms::attn::kH + h) * 2 + 1];
          const float w = std::exp(mx - M);
          L += w * ly;
          const float* src = res.part.data() + (((size_t)qi * a.splits + s) * ms::attn::kH + h) * ms::attn::kD;
          for (int d = 0; d < ms::attn::kD; d++) acc[d] += w * src[d];
        }
        float* dst = res.out.data() + ((size_t)qi * ms::attn::kH + h) * ms::attn::kD;
        for (int d = 0; d < ms::attn::kD; d++) dst[d] = acc[d] / L;
        for (int pi = 0; pi < 32; pi++) {
          const int d = (ms::attn::kD - ms::attn::kRD) + 2 * pi;
          const float x0 = dst[d], x1 = dst[d + 1];
          const float cs = tab[(size_t)p * 64 + 2 * pi];
          const float sn = tab[(size_t)p * 64 + 2 * pi + 1];
          dst[d] = x0 * cs + x1 * sn;
          dst[d + 1] = -x0 * sn + x1 * cs;
        }
      }
    }
  }
  return res;
}

void test_env_parsing() {
  // Unset defaults to false
  {
    ScopedEnv g("MACSEEK_ATTN_DEC_PACKED", nullptr);
    ms::attn::Options o;
    CHECK(o.dec_sparse_packed == false, "Options::dec_sparse_packed default must be false");
    CHECK(ms::attn::dec_sparse_packed_from_env(o.dec_sparse_packed) == false,
          "unset MACSEEK_ATTN_DEC_PACKED defaults to false");
    CHECK(ms::attn::dec_sparse_packed_from_env(true) == true,
          "unset MACSEEK_ATTN_DEC_PACKED respects explicit default true");
    CHECK(ms::attn::parse_dec_sparse_packed_str(nullptr, false) == false, "nullptr -> default false");
    CHECK(ms::attn::parse_dec_sparse_packed_str(nullptr, true) == true, "nullptr -> default true");
  }

  // Empty string falls back to default
  {
    ScopedEnv g("MACSEEK_ATTN_DEC_PACKED", "");
    CHECK(ms::attn::dec_sparse_packed_from_env(false) == false, "empty MACSEEK_ATTN_DEC_PACKED -> default false");
    CHECK(ms::attn::dec_sparse_packed_from_env(true) == true, "empty MACSEEK_ATTN_DEC_PACKED -> default true");
  }

  // Valid integer strings
  {
    ScopedEnv g1("MACSEEK_ATTN_DEC_PACKED", "1");
    CHECK(ms::attn::dec_sparse_packed_from_env(false) == true, "MACSEEK_ATTN_DEC_PACKED=1 -> true");
    ScopedEnv g2("MACSEEK_ATTN_DEC_PACKED", "0");
    CHECK(ms::attn::dec_sparse_packed_from_env(true) == false, "MACSEEK_ATTN_DEC_PACKED=0 -> false");
    ScopedEnv g3("MACSEEK_ATTN_DEC_PACKED", "2");
    CHECK(ms::attn::dec_sparse_packed_from_env(false) == true, "MACSEEK_ATTN_DEC_PACKED=2 -> true");
    ScopedEnv g4("MACSEEK_ATTN_DEC_PACKED", "-1");
    CHECK(ms::attn::dec_sparse_packed_from_env(false) == true, "MACSEEK_ATTN_DEC_PACKED=-1 -> true");
  }

  // Invalid strings fall back safely to default
  for (const char* bad : {"abc", "1abc", "true", "false", "   ", "999999999999999999999999"}) {
    ScopedEnv g("MACSEEK_ATTN_DEC_PACKED", bad);
    CHECK(ms::attn::dec_sparse_packed_from_env(false) == false, "invalid MACSEEK_ATTN_DEC_PACKED='%s' -> false", bad);
    CHECK(ms::attn::dec_sparse_packed_from_env(true) == true, "invalid MACSEEK_ATTN_DEC_PACKED='%s' -> true", bad);
  }
}

void test_gather8_mapping() {
  constexpr int kTpr8 = kNt / 8;
  constexpr int kU4_8 = ms::attn::kD / kTpr8 / 8;
  static_assert(kTpr8 == 16 && kU4_8 == 4, "128 threads / 8 rows = 16 threads/row, 4 uint4/thread");
  int seen[8][64] = {};
  for (int t = 0; t < kNt; t++) {
    const int rr8 = t / kTpr8;
    const int pt8 = t % kTpr8;
    for (int j = 0; j < kU4_8; j++) {
      const int u4_idx = pt8 + j * kTpr8;
      CHECK(rr8 >= 0 && rr8 < 8 && u4_idx >= 0 && u4_idx < 64, "gather8 index out of bounds");
      seen[rr8][u4_idx]++;
    }
  }
  for (int r = 0; r < 8; r++) {
    for (int u = 0; u < 64; u++) {
      CHECK(seen[r][u] == 1, "gather8 cell (%d, %d) written %d times (expected 1)", r, u, seen[r][u]);
    }
  }
}

void test_bitwise_parity() {
  std::mt19937 rng(2027);
  std::normal_distribution<float> dist(0.0f, 0.25f);

  const int max_pos = 1024;
  auto tab = attnref::rope_table(max_pos, true);

  auto run_case = [&](const char* name, int start, int nq, int chunk_start, int ntop, int rows_per_split,
                      float scale_mult, const std::vector<int>& topk) {
    const int R = ms::attn::kWin + ntop;
    const int splits = (R + rows_per_split - 1) / rows_per_split;
    SparseSimArgs a{start, nq, chunk_start, ntop, splits, rows_per_split,
                    scale_mult / std::sqrt((float)ms::attn::kD)};

    std::vector<float> q((size_t)nq * ms::attn::kH * ms::attn::kD);
    for (auto& x : q) x = dist(rng);

    const int n_chunk = std::max(1, start + nq - chunk_start + 1);
    const int n_ckv = 64;
    std::vector<uint16_t> ring(ms::attn::kWin * ms::attn::kD);
    std::vector<uint16_t> chunk((size_t)n_chunk * ms::attn::kD);
    std::vector<uint16_t> ckv((size_t)n_ckv * ms::attn::kD);
    for (auto& x : ring) x = attnref::f32_to_f16(dist(rng));
    for (auto& x : chunk) x = attnref::f32_to_f16(dist(rng));
    for (auto& x : ckv) x = attnref::f32_to_f16(dist(rng));

    std::vector<float> sinks(ms::attn::kH);
    for (auto& s : sinks) s = dist(rng) - 1.0f;

    SparseSimOutputs base = run_sparse_sim(false, a, q, ring, chunk, ckv, topk, sinks, tab);
    SparseSimOutputs pack = run_sparse_sim(true, a, q, ring, chunk, ckv, topk, sinks, tab);

    CHECK(std::memcmp(base.out.data(), pack.out.data(), base.out.size() * sizeof(float)) == 0,
          "%s: out 0-ULP bit-exact (memcmp == 0)", name);
    if (splits > 1) {
      CHECK(std::memcmp(base.part.data(), pack.part.data(), base.part.size() * sizeof(float)) == 0,
            "%s: part 0-ULP bit-exact (memcmp == 0)", name);
      CHECK(std::memcmp(base.ml.data(), pack.ml.data(), base.ml.size() * sizeof(float)) == 0,
            "%s: ml 0-ULP bit-exact (memcmp == 0)", name);
    }

    // Cross-check against fp32/fp64 CPU reference attnref::sparse_attn when scale_mult == 1.0
    if (scale_mult == 1.0f) {
      for (int qi = 0; qi < nq; qi++) {
        const int p = start + qi;
        std::vector<std::vector<float>> row_f32;
        std::vector<const float*> row_ptrs;
        for (int r = 0; r < R; r++) {
          const uint16_t* rp = sparse_rowp(a, qi, p, r, R, ring.data(), chunk.data(), ckv.data(), topk.data());
          if (!rp) continue;
          row_f32.emplace_back(ms::attn::kD);
          for (int d = 0; d < ms::attn::kD; d++) row_f32.back()[d] = attnref::f16_to_f32(rp[d]);
        }
        for (const auto& rv : row_f32) row_ptrs.push_back(rv.data());
        std::vector<float> ref_out(ms::attn::kH * ms::attn::kD, 0.0f);
        attnref::sparse_attn(q.data() + (size_t)qi * ms::attn::kH * ms::attn::kD, tab.data() + (size_t)p * 64,
                             row_ptrs, sinks.data(), ref_out.data());
        double num = 0.0, den = 0.0;
        const float* got = pack.out.data() + (size_t)qi * ms::attn::kH * ms::attn::kD;
        for (size_t i = 0; i < ref_out.size(); i++) {
          const double d = (double)got[i] - (double)ref_out[i];
          num += d * d;
          den += (double)ref_out[i] * (double)ref_out[i];
        }
        const double rel_rms = std::sqrt(num / std::max(den, 1e-30));
        CHECK(rel_rms < 1e-3, "%s [q=%d]: rel_rms vs attnref::sparse_attn = %.3e (expected < 1e-3)", name, qi,
              rel_rms);
      }
    }
  };

  // 1) Empty chunks + single valid row in rt=1 (pos=0: rows 0..126 invalid, only row 127 valid -> any0=0, any1=1)
  run_case("empty-and-rt1-only-pos0", 0, 1, 1, 0, 64, 1.0f, {});

  // 2) Single-half-valid chunks: rt=0 only (any0=1, any1=0), rt=1 only (any0=0, any1=1), empty (any0=0, any1=0), partial
  {
    std::vector<int> topk(ms::attn::kTopk, -1);
    // Chunk 0 of topk (rows 128..143): rt=0 only (rows 0..7 valid, rows 8..15 invalid -> any0=1, any1=0)
    for (int i = 0; i < 8; i++) topk[i] = i;
    // Chunk 1 of topk (rows 144..159): rt=1 only (rows 0..7 invalid, rows 8..15 valid -> any0=0, any1=1)
    for (int i = 8; i < 16; i++) topk[16 + i] = i;
    // Chunk 2 of topk (rows 160..175): empty (all -1 -> any0=0, any1=0)
    // Chunk 3 of topk (rows 176..191): partial in both halves (single row in rt=0, single row in rt=1)
    topk[48 + 3] = 21;
    topk[48 + 11] = 37;
    // Chunk 4 of topk (rows 192..207): full 16 rows valid
    for (int i = 0; i < 16; i++) topk[64 + i] = (i * 5) % 64;
    // Single-split (splits == 1) and multi-split (splits == 10, default dec_rows_split = 64)
    run_case("mixed-single-half-splits1", 200, 1, 201, ms::attn::kTopk, 640, 1.0f, topk);
    run_case("mixed-single-half-splits10", 200, 1, 201, ms::attn::kTopk, 64, 1.0f, topk);
  }

  // 3) All-invalid topk at shallow pos=5 (window has 6 valid rows in rt=1 of last window chunk; all 8 topk splits empty)
  {
    std::vector<int> all_neg(ms::attn::kTopk, -1);
    run_case("shallow-pos5-all-neg-topk", 5, 1, 6, ms::attn::kTopk, 64, 1.0f, all_neg);
  }

  // 4) Full sparse 640 rows across 10 splits (default decode config)
  {
    std::vector<int> full_topk(ms::attn::kTopk);
    for (int i = 0; i < ms::attn::kTopk; i++) full_topk[i] = (i * 7 + 3) % 64;
    run_case("full-640-splits10", 300, 1, 301, ms::attn::kTopk, 64, 1.0f, full_topk);
    // Extreme score magnitudes to stress online softmax rescaling
    run_case("full-640-extreme-scores", 300, 1, 301, ms::attn::kTopk, 64, 25.0f, full_topk);
  }

  // 5) Batched speculative verify (n = 4, chunk_start = start, reading ring + chunk_kv, 10 splits)
  {
    constexpr int kN = 4;
    std::vector<int> verify_topk((size_t)kN * ms::attn::kTopk, -1);
    for (int qi = 0; qi < kN; qi++) {
      for (int i = 0; i < ms::attn::kTopk; i++) {
        // Mix full, rt=0-only, rt=1-only, and empty chunks per token
        const int chunk_id = i / 16;
        if ((chunk_id + qi) % 5 == 0) continue;                     // empty
        if ((chunk_id + qi) % 5 == 1 && (i % 16) >= 8) continue;    // rt=0 only
        if ((chunk_id + qi) % 5 == 2 && (i % 16) < 8) continue;     // rt=1 only
        verify_topk[(size_t)qi * ms::attn::kTopk + i] = (i * 3 + qi * 11) % 64;
      }
    }
    run_case("verify-batched-n4-splits10", 250, kN, 250, ms::attn::kTopk, 64, 1.0f, verify_topk);
  }
}

}  // namespace

int main() {
  test_env_parsing();
  test_gather8_mapping();
  test_bitwise_parity();
  printf("test_attn_dec_packed: %s\n", g_fails ? "FAILED" : "all checks OK");
  return g_fails ? 1 : 0;
}
