// Portable CPU reference tests for packed <= 16 KiB prefill sparse attention kernels
// (attn_pf2_scores_packed / attn_pf2_pv_packed), row-validity bitmasking, folded softmax tile scaling,
// cooperative-tensor lane mapping, and MACSEEK_ATTN_PF2_PACKED / MACSEEK_ATTN_PF2_QBLOCK option parsing.
#include "kernels/attn.hpp"
#include "ref/attn_ref.hpp"

#include <algorithm>
#include <array>
#include <bit>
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

// Mirror of MSL threadgroup unions in src/kernels/attn_sparse_pf2.metal to assert <= 16,384 B at compile time.
struct alignas(16) Uint4Mirror { uint32_t v[4]; };
struct Float2Mirror { float x, y; };

union AttnPf2ScoresTgMirror {
  Uint4Mirror align_dummy;
  uint16_t Kt[2][64 * 64];
  float red[2][64];
  struct {
    uint16_t pad[64 * 64];
    uint32_t vm[4];
  } init;
};
static_assert(sizeof(AttnPf2ScoresTgMirror) == 16384, "AttnPf2ScoresTgMirror must be 16,384 B");
static_assert(alignof(AttnPf2ScoresTgMirror) == 16, "AttnPf2ScoresTgMirror must be 16-byte aligned");

union AttnPf2PvTgMirror {
  Uint4Mirror align_dummy;
  uint16_t Vt[2][64 * 64];
  struct {
    uint16_t pad[64 * 64];
    Float2Mirror mi[64];
    uint32_t tv_mask;
  } init;
};
static_assert(sizeof(AttnPf2PvTgMirror) == 16384, "AttnPf2PvTgMirror must be 16,384 B");
static_assert(alignof(AttnPf2PvTgMirror) == 16, "AttnPf2PvTgMirror must be 16-byte aligned");

// Mirror of cooperative-tensor destination coordinate helpers in src/kernels/attn_sparse_pf2.metal.
inline int pf2_r(int sg, int l) { return ((l >> 1) & 3) + 4 * ((l >> 4) & 1) + 16 * (sg >> 1); }
inline int pf2_c(int sg, int l) { return 4 * (l & 1) + 8 * ((l >> 3) & 1) + 16 * (sg & 1); }
inline int pf2_ri(int i) { return 8 * ((i >> 2) & 1) + 32 * ((i >> 4) & 1); }
inline int pf2_ci(int i) { return (i & 3) + 32 * ((i >> 3) & 1); }

struct Pf2Args {
  int start;
  int nq;
  int q0;
  int chunk_start;
  int ntop;
  int R;
  float scale;
};

const uint16_t* rowp_baseline(const Pf2Args& a, int qb, int r, const uint16_t* ring, const uint16_t* chunk,
                              const uint16_t* ckv, const int* topk) {
  const int p = a.start + qb;
  if (r < ms::attn::kWin) {
    int wp = p - (ms::attn::kWin - 1) + r;
    if (wp < 0) return nullptr;
    return wp >= a.chunk_start ? chunk + (size_t)(wp - a.chunk_start) * ms::attn::kD
                               : ring + (size_t)(wp % ms::attn::kWin) * ms::attn::kD;
  }
  int id = topk[(size_t)(a.q0 + qb) * a.ntop + (r - ms::attn::kWin)];
  return id >= 0 ? ckv + (size_t)id * ms::attn::kD : nullptr;
}

// Simulates attn_pf2_rowp_shared across all 128 threads for a given tile r0..r0+63.
std::array<const uint16_t*, 128> rowp_shared_tile(const Pf2Args& a, int qb, int r0, const uint16_t* ring,
                                                  const uint16_t* chunk, const uint16_t* ckv, const int* topk) {
  std::array<const uint16_t*, 128> out{};
  for (int sg = 0; sg < 4; sg++) {
    int lane_id[32];
    for (int l = 0; l < 32; l++) {
      const int t = sg * 32 + l;
      const int rl = t >> 1;
      const int r = r0 + rl;
      if (r < ms::attn::kWin) {
        lane_id[l] = 0;
      } else {
        lane_id[l] = (l & 1) == 0 ? topk[(size_t)(a.q0 + qb) * a.ntop + (r - ms::attn::kWin)] : 0;
      }
    }
    for (int l = 0; l < 32; l++) {
      const int t = sg * 32 + l;
      const int rl = t >> 1;
      const int r = r0 + rl;
      if (r < ms::attn::kWin) {
        const int wp = a.start + qb - (ms::attn::kWin - 1) + r;
        if (wp < 0) out[t] = nullptr;
        else out[t] = wp >= a.chunk_start ? chunk + (size_t)(wp - a.chunk_start) * ms::attn::kD
                                          : ring + (size_t)(wp % ms::attn::kWin) * ms::attn::kD;
      } else {
        const int id = lane_id[l & ~1];  // simd_shuffle(id, l & ~1u)
        out[t] = id >= 0 ? ckv + (size_t)id * ms::attn::kD : nullptr;
      }
    }
  }
  return out;
}

void test_env_parsing() {
  // Defaults when unset
  {
    ScopedEnv g1("MACSEEK_ATTN_PF2_PACKED", nullptr);
    ScopedEnv g2("MACSEEK_ATTN_PF2_QBLOCK", nullptr);
    ms::attn::Options o;
    CHECK(o.pf2_packed == false, "Options::pf2_packed default must be false");
    CHECK(o.pf2_qblock == 64, "Options::pf2_qblock default must be 64");
    CHECK(ms::attn::pf2_packed_from_env(o.pf2_packed) == false, "unset MACSEEK_ATTN_PF2_PACKED defaults to false");
    CHECK(ms::attn::pf2_qblock_from_env(o.pf2_qblock) == 64, "unset MACSEEK_ATTN_PF2_QBLOCK defaults to 64");
  }

  // Empty strings fall back to defaults
  {
    ScopedEnv g1("MACSEEK_ATTN_PF2_PACKED", "");
    ScopedEnv g2("MACSEEK_ATTN_PF2_QBLOCK", "");
    CHECK(ms::attn::pf2_packed_from_env(false) == false, "empty MACSEEK_ATTN_PF2_PACKED -> default false");
    CHECK(ms::attn::pf2_packed_from_env(true) == true, "empty MACSEEK_ATTN_PF2_PACKED -> default true");
    CHECK(ms::attn::pf2_qblock_from_env(64) == 64, "empty MACSEEK_ATTN_PF2_QBLOCK -> default 64");
  }

  // Valid values
  {
    ScopedEnv g1("MACSEEK_ATTN_PF2_PACKED", "1");
    CHECK(ms::attn::pf2_packed_from_env(false) == true, "MACSEEK_ATTN_PF2_PACKED=1 -> true");
    ScopedEnv g2("MACSEEK_ATTN_PF2_PACKED", "0");
    CHECK(ms::attn::pf2_packed_from_env(true) == false, "MACSEEK_ATTN_PF2_PACKED=0 -> false");
    ScopedEnv g3("MACSEEK_ATTN_PF2_PACKED", "2");
    CHECK(ms::attn::pf2_packed_from_env(false) == true, "MACSEEK_ATTN_PF2_PACKED=2 -> true");
    ScopedEnv g4("MACSEEK_ATTN_PF2_PACKED", "-1");
    CHECK(ms::attn::pf2_packed_from_env(false) == true, "MACSEEK_ATTN_PF2_PACKED=-1 -> true");
  }
  for (int qb : {1, 8, 16, 24, 32, 64, 160}) {
    std::string s = std::to_string(qb);
    ScopedEnv g("MACSEEK_ATTN_PF2_QBLOCK", s.c_str());
    CHECK(ms::attn::pf2_qblock_from_env(64) == qb, "MACSEEK_ATTN_PF2_QBLOCK=%d parsed", qb);
  }

  // Invalid values fall back safely to default
  for (const char* bad : {"abc", "1abc", "true", "false", "   ", "999999999999999999999999"}) {
    ScopedEnv g("MACSEEK_ATTN_PF2_PACKED", bad);
    CHECK(ms::attn::pf2_packed_from_env(false) == false, "invalid MACSEEK_ATTN_PF2_PACKED='%s' -> false", bad);
    CHECK(ms::attn::pf2_packed_from_env(true) == true, "invalid MACSEEK_ATTN_PF2_PACKED='%s' -> default true", bad);
  }
  for (const char* bad : {"0", "-1", "-64", "abc", "16x", "   ", "999999999999999999999999"}) {
    ScopedEnv g("MACSEEK_ATTN_PF2_QBLOCK", bad);
    CHECK(ms::attn::pf2_qblock_from_env(64) == 64, "invalid MACSEEK_ATTN_PF2_QBLOCK='%s' -> default 64", bad);
  }
}

void test_slc_working_set_and_tg_budget() {
  // Verify two-block scratch + gathered ckv working set sizes against 24-32 MiB SLC budget.
  auto scratch_bytes = [](int qb) -> size_t {
    const size_t q = 2u * (size_t)qb;
    const size_t pfQ = q * ms::attn::kH * ms::attn::kD * 2;
    const size_t pfP = q * ms::attn::kH * (ms::attn::kWin + ms::attn::kTopk) * 2;
    const size_t pfML = q * ((ms::attn::kWin + ms::attn::kTopk) / 64) * ms::attn::kH * 8;
    return pfQ + pfP + pfML;
  };
  auto working_set_bytes = [&](int qb) -> size_t {
    // Two pipelined scratch sets + worst-case unique gathered ckv rows for one active block.
    const size_t ckv_block = (size_t)qb * ms::attn::kTopk * ms::attn::kD * 2;
    return scratch_bytes(qb) + ckv_block;
  };

  constexpr size_t kMiB = 1024u * 1024u;
  CHECK(scratch_bytes(16) < scratch_bytes(64), "pf2_qblock=16 scratch strictly smaller than baseline 64");
  CHECK(scratch_bytes(24) < scratch_bytes(64), "pf2_qblock=24 scratch strictly smaller than baseline 64");
  CHECK(working_set_bytes(16) <= 24 * kMiB, "pf2_qblock=16 working set fits in 24 MiB SLC");
  CHECK(working_set_bytes(24) <= 24 * kMiB, "pf2_qblock=24 working set fits in 24 MiB SLC");
  CHECK(working_set_bytes(64) > 32 * kMiB, "baseline pf2_qblock=64 working set exceeds 32 MiB SLC");

  // Verify non-overlapping offsets inside the 16 KiB threadgroup unions.
  AttnPf2ScoresTgMirror stg{};
  CHECK((uintptr_t)&stg.init.vm[0] == (uintptr_t)&stg.Kt[1][0], "scores vm[] aliases start of Kt[1]");
  CHECK((uintptr_t)&stg.red[0][0] == (uintptr_t)&stg.Kt[0][0], "scores red[][] aliases start of Kt[0]");
  AttnPf2PvTgMirror ptg{};
  CHECK((uintptr_t)&ptg.init.mi[0] == (uintptr_t)&ptg.Vt[1][0], "pv mi[] aliases start of Vt[1]");
  CHECK((uintptr_t)&ptg.init.tv_mask >= (uintptr_t)&ptg.Vt[1][0] &&
            (uintptr_t)(&ptg.init.tv_mask + 1) <= (uintptr_t)(&ptg.Vt[1][0] + 64 * 64),
        "pv tv_mask fits within Vt[1]");
}

void test_cooperative_tensor_and_row_validity_masks() {
  // 1. Verify (R0 + ri(i), C0 + ci(i)) is a bijection onto 64x64 and hh matches attn_pf2_ri(i).
  int seen[64][64] = {};
  for (int sg = 0; sg < 4; sg++) {
    for (int l = 0; l < 32; l++) {
      const int R0 = pf2_r(sg, l), C0 = pf2_c(sg, l);
      for (int i = 0; i < 32; i++) {
        const int r = R0 + pf2_ri(i);
        const int c = C0 + pf2_ci(i);
        CHECK(r >= 0 && r < 64 && c >= 0 && c < 64, "coord in bounds (%d, %d)", r, c);
        seen[r][c]++;
        const int hh = ((i >> 2) & 1) | (((i >> 4) & 1) << 1);
        const int h = R0 + 8 * (hh & 1) + 32 * (hh >> 1);
        CHECK(h == r, "hh=%d head %d matches pf2_ri row %d (i=%d)", hh, h, r, i);
      }
    }
  }
  for (int r = 0; r < 64; r++)
    for (int c = 0; c < 64; c++)
      CHECK(seen[r][c] == 1, "cell (%d,%d) covered exactly once (got %d)", r, c, seen[r][c]);

  // 2. Verify 4-simdgroup simd_or row-validity bitmasking (vm_lo, vm_hi) against baseline vf[64] + anyv.
  auto check_mask = [](const std::array<bool, 64>& valid_rows, const char* label) {
    int vf[64] = {};
    int anyv = 0;
    for (int rl = 0; rl < 64; rl++) {
      vf[rl] = valid_rows[rl] ? 1 : 0;
      if (valid_rows[rl]) anyv = 1;
    }
    uint32_t vm[4] = {};
    for (int sg = 0; sg < 4; sg++) {
      uint32_t sg_vm = 0;
      for (int l = 0; l < 32; l++) {
        const int t = sg * 32 + l;
        const int rl = t >> 1, part = t & 1;
        const uint32_t sg_bit = (part == 0 && valid_rows[rl]) ? (1u << (l >> 1)) : 0u;
        sg_vm |= sg_bit;
      }
      vm[sg] = sg_vm;
    }
    const uint32_t vm_lo = vm[0] | (vm[1] << 16);
    const uint32_t vm_hi = vm[2] | (vm[3] << 16);
    const bool packed_any = (vm_lo | vm_hi) != 0u;
    CHECK(packed_any == (anyv != 0), "anyv mismatch for %s", label);
    for (int col = 0; col < 64; col++) {
      const bool pv = (((col < 32 ? vm_lo : vm_hi) >> (col & 31)) & 1u) != 0u;
      CHECK(pv == (vf[col] != 0), "bit %d mismatch for %s", col, label);
    }
  };

  std::array<bool, 64> mask{};
  check_mask(mask, "all-invalid");
  mask.fill(true);
  check_mask(mask, "all-valid");

  for (int r = 0; r < 64; r++) {
    mask.fill(false);
    mask[r] = true;
    char buf[32];
    snprintf(buf, sizeof buf, "single-row-%d", r);
    check_mask(mask, buf);
  }

  for (int r = 0; r < 64; r++) mask[r] = (r & 1) == 0;
  check_mask(mask, "even-rows");
  for (int r = 0; r < 64; r++) mask[r] = (r & 1) == 1;
  check_mask(mask, "odd-rows");

  std::mt19937 rng(1337);
  for (int trial = 0; trial < 32; trial++) {
    for (int r = 0; r < 64; r++) mask[r] = (rng() & 3u) == 0u;
    check_mask(mask, "random-mask");
  }
}

// Bit-exact CPU simulation of baseline attn_pf2_scores + attn_pf2_pv[_f16] vs packed attn_pf2_scores_packed + attn_pf2_pv_packed[_f16].
struct Pf2Outputs {
  std::vector<uint16_t> P;       // [64][R]
  std::vector<float> ML;         // [nt][64][2]
  std::vector<float> out;        // [64][512] (when out_f16 == false)
  std::vector<uint16_t> out_f16; // [64][512] (when out_f16 == true)
};

Pf2Outputs run_folded_sim(bool packed, const Pf2Args& a, int qb, const std::vector<uint16_t>& Qh,
                          const std::vector<uint16_t>& ring, const std::vector<uint16_t>& chunk,
                          const std::vector<uint16_t>& ckv, const std::vector<int>& topk,
                          const std::vector<float>& sinks, const std::vector<float>& tab,
                          bool out_f16 = false) {
  const int nt = a.R / 64;
  Pf2Outputs res;
  res.P.assign((size_t)ms::attn::kH * a.R, 0);
  res.ML.assign((size_t)nt * ms::attn::kH * 2, 0.0f);
  if (out_f16) res.out_f16.assign((size_t)ms::attn::kH * ms::attn::kD, 0);
  else res.out.assign((size_t)ms::attn::kH * ms::attn::kD, 0.0f);

  // ---- Pass 1: scores ----
  for (int tile = 0; tile < nt; tile++) {
    const int r0 = tile * 64;
    const auto shared_ptrs = rowp_shared_tile(a, qb, r0, ring.data(), chunk.data(), ckv.data(), topk.data());
    // Check shared rowp matches baseline rowp on every thread
    if (packed) {
      for (int t = 0; t < 128; t++) {
        const uint16_t* bp = rowp_baseline(a, qb, r0 + (t >> 1), ring.data(), chunk.data(), ckv.data(), topk.data());
        CHECK(shared_ptrs[t] == bp, "rowp_shared mismatch at tile %d t %d", tile, t);
      }
    }

    int vf[64] = {};
    int anyv = 0;
    uint32_t vm_lo = 0, vm_hi = 0;
    if (!packed) {
      for (int rl = 0; rl < 64; rl++) {
        const uint16_t* src = rowp_baseline(a, qb, r0 + rl, ring.data(), chunk.data(), ckv.data(), topk.data());
        vf[rl] = src != nullptr ? 1 : 0;
        if (src) anyv = 1;
      }
    } else {
      uint32_t vm[4] = {};
      for (int sg = 0; sg < 4; sg++) {
        uint32_t sg_vm = 0;
        for (int l = 0; l < 32; l++) {
          const int t = sg * 32 + l;
          const int part = t & 1;
          sg_vm |= (part == 0 && shared_ptrs[t] != nullptr) ? (1u << (l >> 1)) : 0u;
        }
        vm[sg] = sg_vm;
      }
      vm_lo = vm[0] | (vm[1] << 16);
      vm_hi = vm[2] | (vm[3] << 16);
      anyv = (vm_lo | vm_hi) != 0u ? 1 : 0;
    }

    if (!anyv) {
      for (int h = 0; h < 64; h++) {
        res.ML[(tile * 64 + h) * 2 + 0] = -INFINITY;
        res.ML[(tile * 64 + h) * 2 + 1] = 0.0f;
      }
      continue;
    }

    // Compute 64x64 dot product tile S_raw[h][col] in fp32 over fp16 inputs (identical for both paths)
    float S_raw[64][64] = {};
    for (int col = 0; col < 64; col++) {
      const uint16_t* row = packed ? shared_ptrs[col * 2]
                                   : rowp_baseline(a, qb, r0 + col, ring.data(), chunk.data(), ckv.data(), topk.data());
      if (!row) continue;
      for (int h = 0; h < 64; h++) {
        float acc = 0.0f;
        for (int d = 0; d < ms::attn::kD; d++) {
          acc += attnref::f16_to_f32(Qh[(size_t)h * ms::attn::kD + d]) * attnref::f16_to_f32(row[d]);
        }
        S_raw[h][col] = acc;
      }
    }

    // Simulate the exact 128-thread cooperative-tensor epilogue (4 simdgroups x 32 lanes)
    float cT[128][32];
    float m4[128][4];
    float red[2][64] = {};
    for (int sg = 0; sg < 4; sg++) {
      for (int l = 0; l < 32; l++) {
        const int t = sg * 32 + l;
        const int R0 = pf2_r(sg, l), C0 = pf2_c(sg, l);
        for (int i = 0; i < 32; i++) cT[t][i] = S_raw[R0 + pf2_ri(i)][C0 + pf2_ci(i)];
        for (int hh = 0; hh < 4; hh++) {
          float m = -INFINITY;
          for (int x = 0; x < 8; x++) {
            const int i = (x & 3) | ((hh & 1) << 2) | ((x >> 2) << 3) | ((hh >> 1) << 4);
            const int col = C0 + pf2_ci(i);
            const bool valid = packed ? ((((col < 32 ? vm_lo : vm_hi) >> (col & 31)) & 1u) != 0u) : (vf[col] != 0);
            float s = valid ? cT[t][i] * a.scale : -INFINITY;
            cT[t][i] = s;
            m = std::fmax(m, s);
          }
          m4[t][hh] = m;
        }
      }
      // simd_shuffle_xor(m, 1) then simd_shuffle_xor(m, 8)
      for (int sh : {1, 8}) {
        float tmp[32][4];
        for (int l = 0; l < 32; l++)
          for (int hh = 0; hh < 4; hh++) tmp[l][hh] = std::fmax(m4[sg * 32 + l][hh], m4[sg * 32 + (l ^ sh)][hh]);
        for (int l = 0; l < 32; l++)
          for (int hh = 0; hh < 4; hh++) m4[sg * 32 + l][hh] = tmp[l][hh];
      }
      for (int l = 0; l < 32; l++) {
        if ((l & 9) == 0) {
          const int R0 = pf2_r(sg, l);
          for (int hh = 0; hh < 4; hh++) red[sg & 1][R0 + 8 * (hh & 1) + 32 * (hh >> 1)] = m4[sg * 32 + l][hh];
        }
      }
    }

    float s4[128][4];
    // Phase A (before threadgroup_barrier): all 4 simdgroups read red[0..1] for m4 and compute P + s4.
    for (int sg = 0; sg < 4; sg++) {
      for (int l = 0; l < 32; l++) {
        const int t = sg * 32 + l;
        const int R0 = pf2_r(sg, l), C0 = pf2_c(sg, l);
        for (int hh = 0; hh < 4; hh++) {
          const int h = R0 + 8 * (hh & 1) + 32 * (hh >> 1);
          m4[t][hh] = std::fmax(red[0][h], red[1][h]);
          float sum = 0.0f;
          for (int jx = 0; jx < 2; jx++) {
            for (int c = 0; c < 4; c++) {
              const int i = c | ((hh & 1) << 2) | (jx << 3) | ((hh >> 1) << 4);
              float e = std::exp(cT[t][i] - m4[t][hh]);
              sum += e;
              res.P[(size_t)h * a.R + r0 + C0 + 32 * jx + c] = attnref::f32_to_f16(e);
            }
          }
          s4[t][hh] = sum;
        }
      }
      for (int sh : {1, 8}) {
        float tmp[32][4];
        for (int l = 0; l < 32; l++)
          for (int hh = 0; hh < 4; hh++) tmp[l][hh] = s4[sg * 32 + l][hh] + s4[sg * 32 + (l ^ sh)][hh];
        for (int l = 0; l < 32; l++)
          for (int hh = 0; hh < 4; hh++) s4[sg * 32 + l][hh] = tmp[l][hh];
      }
    }
    // Phase B (after threadgroup_barrier): write s4 into red[sg & 1].
    for (int sg = 0; sg < 4; sg++) {
      for (int l = 0; l < 32; l++) {
        if ((l & 9) == 0) {
          const int R0 = pf2_r(sg, l);
          for (int hh = 0; hh < 4; hh++) red[sg & 1][R0 + 8 * (hh & 1) + 32 * (hh >> 1)] = s4[sg * 32 + l][hh];
        }
      }
    }
    for (int sg = 0; sg < 4; sg++) {
      for (int l = 0; l < 32; l++) {
        if ((l & 9) == 0 && (sg & 1) == 0) {
          const int R0 = pf2_r(sg, l);
          for (int hh = 0; hh < 4; hh++) {
            const int h = R0 + 8 * (hh & 1) + 32 * (hh >> 1);
            res.ML[(tile * 64 + h) * 2 + 0] = m4[sg * 32 + l][hh];
            res.ML[(tile * 64 + h) * 2 + 1] = red[0][h] + red[1][h];
          }
        }
      }
    }
  }

  // ---- Pass 2: PV ----
  float al[10][64] = {};
  int tv[10] = {};
  Float2Mirror mi[64] = {};
  uint32_t tv_mask = 0;
  for (int h = 0; h < 64; h++) {
    float M = sinks[h];
    for (int k = 0; k < nt; k++) M = std::fmax(M, res.ML[(k * 64 + h) * 2 + 0]);
    float L = std::exp(sinks[h] - M);
    for (int k = 0; k < nt; k++) {
      float mx = res.ML[(k * 64 + h) * 2 + 0];
      float ly = res.ML[(k * 64 + h) * 2 + 1];
      L += ly * std::exp(mx - M);
    }
    const float inv = 1.0f / L;
    if (!packed) {
      for (int k = 0; k < nt; k++) {
        float mk = res.ML[(k * 64 + h) * 2 + 0];
        al[k][h] = mk == -INFINITY ? 0.0f : std::exp(mk - M) * inv;
      }
      if (h < nt) tv[h] = res.ML[(h * 64) * 2 + 0] != -INFINITY ? 1 : 0;
    } else {
      mi[h] = {M, inv};
    }
  }
  if (packed) {
    for (int l = 0; l < 32; l++) {
      if (l < nt && res.ML[(l * 64) * 2 + 0] != -INFINITY) tv_mask |= (1u << l);
    }
  }

  for (int ds = 0; ds < ms::attn::kD / 64; ds++) {
    const int d0 = ds * 64;
    float acc[128][32] = {};
    auto next_valid = [&](int k) {
      while (k < nt && (packed ? (((tv_mask >> k) & 1u) == 0u) : !tv[k])) k++;
      return k;
    };
    for (int k = next_valid(0); k < nt; k = next_valid(k + 1)) {
      const auto shared_ptrs = rowp_shared_tile(a, qb, k * 64, ring.data(), chunk.data(), ckv.data(), topk.data());
      float PV[64][64] = {};
      for (int h = 0; h < 64; h++) {
        for (int c = 0; c < 64; c++) {
          float sum = 0.0f;
          for (int rl = 0; rl < 64; rl++) {
            const uint16_t* row = packed ? shared_ptrs[rl * 2]
                                         : rowp_baseline(a, qb, k * 64 + rl, ring.data(), chunk.data(), ckv.data(), topk.data());
            if (!row) continue;
            sum += attnref::f16_to_f32(res.P[(size_t)h * a.R + k * 64 + rl]) * attnref::f16_to_f32(row[d0 + c]);
          }
          PV[h][c] = sum;
        }
      }
      for (int sg = 0; sg < 4; sg++) {
        for (int l = 0; l < 32; l++) {
          const int t = sg * 32 + l;
          const int R0 = pf2_r(sg, l), C0 = pf2_c(sg, l);
          float a4[4] = {};
          if (packed) {
            for (int hh = 0; hh < 4; hh++) {
              const int h = R0 + 8 * (hh & 1) + 32 * (hh >> 1);
              const float mk = res.ML[(k * 64 + h) * 2 + 0];
              a4[hh] = mk == -INFINITY ? 0.0f : std::exp(mk - mi[h].x) * mi[h].y;
            }
          }
          for (int i = 0; i < 32; i++) {
            const float tmp = PV[R0 + pf2_ri(i)][C0 + pf2_ci(i)];
            const float alpha = packed ? a4[((i >> 2) & 1) | (((i >> 4) & 1) << 1)] : al[k][R0 + pf2_ri(i)];
            acc[t][i] = std::fma(alpha, tmp, acc[t][i]);
          }
        }
      }
    }
    const int p = a.start + qb;
    for (int sg = 0; sg < 4; sg++) {
      for (int l = 0; l < 32; l++) {
        const int t = sg * 32 + l;
        const int R0 = pf2_r(sg, l), C0 = pf2_c(sg, l);
        for (int g = 0; g < 8; g++) {
          const int i = 4 * g, h = R0 + pf2_ri(i), d = d0 + C0 + pf2_ci(i);
          float v[4] = {acc[t][i], acc[t][i + 1], acc[t][i + 2], acc[t][i + 3]};
          if (d >= ms::attn::kD - ms::attn::kRD) {
            const int pi = (d - (ms::attn::kD - ms::attn::kRD)) / 2;
            const float c0 = tab[(size_t)p * 64 + 2 * pi], s0 = tab[(size_t)p * 64 + 2 * pi + 1];
            const float c1 = tab[(size_t)p * 64 + 2 * (pi + 1)], s1 = tab[(size_t)p * 64 + 2 * (pi + 1) + 1];
            const float x0 = v[0], y0 = v[1], x1 = v[2], y1 = v[3];
            v[0] = x0 * c0 + y0 * s0;
            v[1] = -x0 * s0 + y0 * c0;
            v[2] = x1 * c1 + y1 * s1;
            v[3] = -x1 * s1 + y1 * c1;
          }
          if (out_f16) {
            for (int j = 0; j < 4; j++) res.out_f16[(size_t)h * ms::attn::kD + d + j] = attnref::f32_to_f16(v[j]);
          } else {
            for (int j = 0; j < 4; j++) res.out[(size_t)h * ms::attn::kD + d + j] = v[j];
          }
        }
      }
    }
  }
  return res;
}

void test_folded_bitwise_parity() {
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.25f);

  const int max_pos = 1024;
  auto tab = attnref::rope_table(max_pos, true);

  auto run_case = [&](const char* name, int pos, int chunk_start, int ntop, float score_scale_mult,
                      const std::vector<int>& topk_row) {
    const int R = ms::attn::kWin + ntop;
    Pf2Args a{pos, 1, 0, chunk_start, ntop, R, score_scale_mult / std::sqrt((float)ms::attn::kD)};

    std::vector<float> q_raw(ms::attn::kH * ms::attn::kD);
    std::vector<uint16_t> Qh(ms::attn::kH * ms::attn::kD);
    for (int h = 0; h < ms::attn::kH; h++) {
      for (int d = 0; d < ms::attn::kD; d++) q_raw[(size_t)h * ms::attn::kD + d] = dist(rng);
      std::vector<float> qr(q_raw.begin() + (size_t)h * ms::attn::kD, q_raw.begin() + (size_t)(h + 1) * ms::attn::kD);
      attnref::rope(qr.data() + (ms::attn::kD - ms::attn::kRD), tab.data() + (size_t)pos * 64, false);
      for (int d = 0; d < ms::attn::kD; d++) Qh[(size_t)h * ms::attn::kD + d] = attnref::f32_to_f16(qr[d]);
    }

    const int n_chunk = std::max(1, pos - chunk_start + 1);
    const int n_ckv = 64;
    std::vector<uint16_t> ring(ms::attn::kWin * ms::attn::kD);
    std::vector<uint16_t> chunk((size_t)n_chunk * ms::attn::kD);
    std::vector<uint16_t> ckv((size_t)n_ckv * ms::attn::kD);
    for (auto& x : ring) x = attnref::f32_to_f16(dist(rng));
    for (auto& x : chunk) x = attnref::f32_to_f16(dist(rng));
    for (auto& x : ckv) x = attnref::f32_to_f16(dist(rng));

    std::vector<float> sinks(ms::attn::kH);
    for (auto& s : sinks) s = dist(rng) - 1.0f;

    Pf2Outputs base = run_folded_sim(false, a, 0, Qh, ring, chunk, ckv, topk_row, sinks, tab, false);
    Pf2Outputs pack = run_folded_sim(true, a, 0, Qh, ring, chunk, ckv, topk_row, sinks, tab, false);
    Pf2Outputs base_f16 = run_folded_sim(false, a, 0, Qh, ring, chunk, ckv, topk_row, sinks, tab, true);
    Pf2Outputs pack_f16 = run_folded_sim(true, a, 0, Qh, ring, chunk, ckv, topk_row, sinks, tab, true);

    CHECK(base.P == pack.P, "%s: P matrix 0-ULP bit-exact", name);
    bool ml_exact = true;
    for (size_t i = 0; i < base.ML.size(); i++) {
      if (std::bit_cast<uint32_t>(base.ML[i]) != std::bit_cast<uint32_t>(pack.ML[i])) { ml_exact = false; break; }
    }
    CHECK(ml_exact, "%s: ML (m_t, l_t) 0-ULP bit-exact", name);

    bool out_exact = true;
    for (size_t i = 0; i < base.out.size(); i++) {
      if (std::bit_cast<uint32_t>(base.out[i]) != std::bit_cast<uint32_t>(pack.out[i])) { out_exact = false; break; }
    }
    CHECK(out_exact, "%s: output tensor 0-ULP bit-exact", name);

    std::vector<uint16_t> expected_f16(base.out.size());
    for (size_t i = 0; i < base.out.size(); i++) expected_f16[i] = attnref::f32_to_f16(base.out[i]);
    CHECK(base_f16.out_f16 == expected_f16, "%s: attn_pf2_pv_f16 0-ULP bit-exact vs F32+cast", name);
    CHECK(pack_f16.out_f16 == expected_f16, "%s: attn_pf2_pv_packed_f16 0-ULP bit-exact vs F32+cast", name);

    // Cross-check against scalar fp32/fp64 CPU reference attnref::sparse_attn when score_scale_mult == 1.0
    if (score_scale_mult == 1.0f) {
      std::vector<std::vector<float>> row_f32;
      std::vector<const float*> row_ptrs;
      for (int r = 0; r < R; r++) {
        const uint16_t* rp = rowp_baseline(a, 0, r, ring.data(), chunk.data(), ckv.data(), topk_row.data());
        if (!rp) continue;
        row_f32.emplace_back(ms::attn::kD);
        for (int d = 0; d < ms::attn::kD; d++) row_f32.back()[d] = attnref::f16_to_f32(rp[d]);
      }
      for (const auto& rv : row_f32) row_ptrs.push_back(rv.data());
      std::vector<float> ref_out(ms::attn::kH * ms::attn::kD, 0.0f);
      attnref::sparse_attn(q_raw.data(), tab.data() + (size_t)pos * 64, row_ptrs, sinks.data(), ref_out.data());
      double num = 0.0, den = 0.0;
      for (size_t i = 0; i < ref_out.size(); i++) {
        double d = (double)pack.out[i] - (double)ref_out[i];
        num += d * d;
        den += (double)ref_out[i] * (double)ref_out[i];
      }
      const double rel_rms = std::sqrt(num / std::max(den, 1e-30));
      CHECK(rel_rms < 1e-3, "%s: rel_rms vs attnref::sparse_attn = %.3e (expected < 1e-3)", name, rel_rms);
    }
  };

  // Case 1: shallow pos=0, window-only (127 invalid leading rows -> tile 0 all invalid, tile 1 has 1 valid row)
  run_case("shallow-pos0-window-only", 0, 0, 0, 1.0f, {});

  // Case 2: shallow pos=5, sparse with all -1 topk (only 6 valid window rows; 9 of 10 tiles skipped!)
  std::vector<int> all_neg(ms::attn::kTopk, -1);
  run_case("shallow-pos5-all-neg-topk", 5, 0, ms::attn::kTopk, 1.0f, all_neg);

  // Case 3: sparse with mixed valid/invalid tiles (some all-invalid holes, some partial, some full)
  std::vector<int> mixed_topk(ms::attn::kTopk, -1);
  for (int i = 0; i < 64; i++) mixed_topk[i] = i % 64;            // tile 2: all valid
  // tile 3 (64..127): all -1 (skipped)
  mixed_topk[128 + 0] = 7;                                        // tile 4: single valid row at 0
  mixed_topk[128 + 63] = 19;                                      // tile 4: single valid row at 63
  // tile 5..7: all -1 (skipped)
  for (int i = 384; i < 448; i++) mixed_topk[i] = (i & 1) ? (i % 64) : -1;  // tile 8: alternating
  for (int i = 448; i < 512; i++) mixed_topk[i] = (i * 3) % 64;   // tile 9: all valid
  run_case("sparse-mixed-holes", 200, 150, ms::attn::kTopk, 1.0f, mixed_topk);

  // Case 4: full sparse, all 640 rows valid, deep ring + chunk split
  std::vector<int> full_topk(ms::attn::kTopk);
  for (int i = 0; i < ms::attn::kTopk; i++) full_topk[i] = (i * 7 + 3) % 64;
  run_case("sparse-full-640", 300, 260, ms::attn::kTopk, 1.0f, full_topk);

  // Case 5: extreme score magnitudes (tests exp(S - m_t) and exp(m_t - M) stability + 0-ULP parity)
  run_case("sparse-extreme-scores", 300, 260, ms::attn::kTopk, 25.0f, mixed_topk);
}

void test_pv_f16_boundary_and_subnormal_rope() {
  // Verify FP32 inverse RoPE -> half4 conversion matches separate F32 store + f32_to_f16 on boundary/subnormal values.
  auto tab = attnref::rope_table(16, true);
  const float edge_vals[] = {
      0.0f, -0.0f, 1e-7f, -5.9604645e-8f, 6.0975552e-5f, 6.1035156e-5f,
      1.0f + 0.00048828125f, 1.0f + 0.0009765625f + 0.00048828125f,
      65504.0f, -65504.0f, 70000.0f, -70000.0f,
  };
  constexpr int n_edges = (int)(sizeof(edge_vals) / sizeof(edge_vals[0]));
  for (int p : {0, 1, 7, 15}) {
    for (int d = 0; d < ms::attn::kD; d += 4) {
      float v_f32[4], v_dir[4];
      for (int j = 0; j < 4; j++) {
        v_f32[j] = v_dir[j] = edge_vals[(d + j + p * 5) % n_edges];
      }
      if (d >= ms::attn::kD - ms::attn::kRD) {
        const int pi = (d - (ms::attn::kD - ms::attn::kRD)) / 2;
        const float c0 = tab[(size_t)p * 64 + 2 * pi], s0 = tab[(size_t)p * 64 + 2 * pi + 1];
        const float c1 = tab[(size_t)p * 64 + 2 * (pi + 1)], s1 = tab[(size_t)p * 64 + 2 * (pi + 1) + 1];
        auto rot_inv = [&](float* v) {
          const float x0 = v[0], y0 = v[1], x1 = v[2], y1 = v[3];
          v[0] = x0 * c0 + y0 * s0;
          v[1] = -x0 * s0 + y0 * c0;
          v[2] = x1 * c1 + y1 * s1;
          v[3] = -x1 * s1 + y1 * c1;
        };
        rot_inv(v_f32);
        rot_inv(v_dir);
      }
      for (int j = 0; j < 4; j++) {
        const uint16_t base_h = attnref::f32_to_f16(v_f32[j]);
        const uint16_t direct_h = attnref::f32_to_f16(v_dir[j]);
        if (base_h != direct_h) {
          CHECK(false, "boundary inverse-RoPE f16 mismatch at p=%d d=%d j=%d: 0x%04x vs 0x%04x",
                p, d, j, base_h, direct_h);
          return;
        }
      }
    }
  }
}

}  // namespace

int main() {
  test_env_parsing();
  test_slc_working_set_and_tg_budget();
  test_cooperative_tensor_and_row_validity_masks();
  test_folded_bitwise_parity();
  test_pv_f16_boundary_and_subnormal_rope();
  printf("test_attn_pf2_packed: %s\n", g_fails ? "FAILED" : "all checks OK");
  return g_fails ? 1 : 0;
}
