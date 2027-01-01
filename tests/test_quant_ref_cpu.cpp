// Self-contained 0-ULP bit-exact verification of CPU reference dequantization (tests/ref/dequant.cpp)
// for all 19 supported types (F32, F16, BF16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M,
// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, MXFP4, Q1_0) with zero Homebrew libggml dependency
// and zero SKIP lines.
#include "kernels/quant.hpp"
#include "kernels/quant_grids.h"
#include "ref/dequant.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using ms::q::QType;

namespace {

static const uint64_t kIQ1S[2048] = {Q_IQ1S_GRID_VALUES};
static const uint64_t kIQ2XXS[256] = {Q_IQ2XXS_GRID_VALUES};
static const uint64_t kIQ2XS[512] = {Q_IQ2XS_GRID_VALUES};
static const uint64_t kIQ2S[1024] = {Q_IQ2S_GRID_VALUES};
static const uint32_t kIQ3XXS[256] = {Q_IQ3XXS_GRID_VALUES};
static const uint32_t kIQ3S[512] = {Q_IQ3S_GRID_VALUES};
static const uint8_t kSigns[128] = {Q_KSIGNS_IQ2XS_VALUES};
static const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static const int8_t kFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

static inline uint32_t fbits(float f) { return std::bit_cast<uint32_t>(f); }
static inline float bitsf(uint32_t u) { return std::bit_cast<float>(u); }
static inline void wr16(uint8_t* p, uint16_t v) { memcpy(p, &v, 2); }
static inline void wr32(uint8_t* p, uint32_t v) { memcpy(p, &v, 4); }

static int check_exact(QType t, const float* got, const float* exp, int64_t n, const char* label) {
  int64_t bad = 0;
  for (int64_t i = 0; i < n; i++) {
    if (fbits(got[i]) != fbits(exp[i])) {
      if (bad < 3) {
        fprintf(stderr, "  MISMATCH %s (%s) [%lld]: got=%.9g (0x%08x) exp=%.9g (0x%08x)\n",
                ms::q::type_name(t), label, (long long)i, got[i], fbits(got[i]), exp[i], fbits(exp[i]));
      }
      bad++;
    }
  }
  printf("  %-8s %-24s n=%-5lld %s\n", ms::q::type_name(t), label, (long long)n, bad ? "MISMATCH" : "0-ULP exact");
  return bad ? 1 : 0;
}

// Platform-independent SplitMix64 PRNG (identical byte stream across Linux x86_64 and macOS arm64).
struct SplitMix64 {
  uint64_t s;
  explicit SplitMix64(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  uint8_t byte() { return (uint8_t)(next() >> 56); }
};

// Deterministic multi-block byte generator with valid FP16/E8M0 scales (zero libc++/libstdc++ RNG divergence).
static std::vector<uint8_t> det_blocks(QType t, int64_t n_blocks, uint64_t seed) {
  SplitMix64 rng(seed);
  const size_t bb = ms::q::block_bytes(t);
  std::vector<uint8_t> out((size_t)n_blocks * bb);
  for (auto& b : out) b = rng.byte();

  // Valid positive FP16 scales in [0.00390625 .. 0.5] (exact power-of-2 / clean mantissa halfs, never NaN/Inf).
  static const uint16_t kScales[8] = {0x2400, 0x2800, 0x2C00, 0x3000, 0x3200, 0x3400, 0x3600, 0x3800};
  auto sc16 = [&]() -> uint16_t { return kScales[rng.next() & 7]; };

  for (int64_t b = 0; b < n_blocks; b++) {
    uint8_t* p = out.data() + (size_t)b * bb;
    switch (t) {
      case QType::F32: {
        float f = ((int)(rng.next() & 0xFFFF) - 32768) * 0.001953125f;
        memcpy(p, &f, 4);
      } break;
      case QType::F16: {
        uint16_t h = sc16() | (uint16_t)((rng.next() & 1) << 15);
        wr16(p, h);
      } break;
      case QType::BF16: {
        uint16_t h = (uint16_t)(0x3E00 + (rng.next() & 0x01FF)) | (uint16_t)((rng.next() & 1) << 15);
        wr16(p, h);
      } break;
      case QType::Q8_0: case QType::IQ4_NL: case QType::IQ1_S: case QType::IQ2_XXS: case QType::IQ2_XS:
      case QType::IQ2_S: case QType::IQ3_XXS: case QType::IQ3_S: case QType::Q1_0:
        wr16(p, sc16());
        break;
      case QType::IQ1_M: {
        uint16_t dh = sc16();
        for (int k = 0; k < 4; k++) {
          uint16_t cur;
          memcpy(&cur, p + 48 + 2 * k, 2);
          cur = (uint16_t)((cur & 0x0FFF) | (((dh >> (4 * k)) & 0xF) << 12));
          wr16(p + 48 + 2 * k, cur);
        }
      } break;
      case QType::Q2_K: wr16(p + 80, sc16()); wr16(p + 82, sc16()); break;
      case QType::Q3_K: wr16(p + 108, sc16()); break;
      case QType::Q4_K: case QType::Q5_K: wr16(p, sc16()); wr16(p + 2, sc16()); break;
      case QType::Q6_K: wr16(p + 208, sc16()); break;
      case QType::MXFP4: p[0] = (uint8_t)(122 + (rng.next() % 8)); break;
      case QType::Q4_0: wr16(p, sc16()); break;
    }
  }
  return out;
}

static uint64_t fnv1a_bits(const float* y, int64_t n) {
  uint64_t h = 14695981039346656037ull;
  for (int64_t i = 0; i < n; i++) {
    uint32_t u = fbits(y[i]);
    for (int b = 0; b < 4; b++) {
      h ^= (uint8_t)((u >> (8 * b)) & 0xFFu);
      h *= 1099511628211ull;
    }
  }
  return h;
}

// ----------------------------------------------------------------------------------------------------------------
// 1. Analytical first-principles block tests (0-ULP bit-exact against format math for all 19 types)
// ----------------------------------------------------------------------------------------------------------------
static int test_analytical_vectors() {
  int fails = 0;
  printf("analytical 0-ULP golden vectors:\n");

  // F32
  {
    const float exp[8] = {0.0f, -0.0f, 1.0f, -2.5f, 3.14159265f, 65504.0f, -1e-6f, 1e6f};
    float got[8] = {};
    ref::dequant_row(QType::F32, exp, got, 8);
    fails += check_exact(QType::F32, got, exp, 8, "analytical");
  }

  // F16
  {
    const uint16_t raw[8] = {0x0000, 0x8000, 0x3C00, 0xBC00, 0x4000, 0x3800, 0x7BFF, 0x0400};
    const float exp[8] = {0.0f, -0.0f, 1.0f, -1.0f, 2.0f, 0.5f, 65504.0f, 1.0f / 16384.0f};
    float got[8] = {};
    ref::dequant_row(QType::F16, raw, got, 8);
    fails += check_exact(QType::F16, got, exp, 8, "analytical");
  }

  // BF16
  {
    const uint16_t raw[6] = {0x0000, 0x8000, 0x3F80, 0xBF80, 0x4049, 0x3E80};
    const float exp[6] = {0.0f, -0.0f, 1.0f, -1.0f, bitsf(0x40490000u), 0.25f};
    float got[6] = {};
    ref::dequant_row(QType::BF16, raw, got, 6);
    fails += check_exact(QType::BF16, got, exp, 6, "analytical");
  }

  // Q8_0 (d = 0.5f, qs[j] = j - 16)
  {
    uint8_t blk[34] = {};
    wr16(blk, 0x3800);  // 0.5f
    float exp[32], got[32];
    for (int j = 0; j < 32; j++) {
      blk[2 + j] = (uint8_t)(int8_t)(j - 16);
      exp[j] = (float)(j - 16) * 0.5f;
    }
    ref::dequant_row(QType::Q8_0, blk, got, 32);
    fails += check_exact(QType::Q8_0, got, exp, 32, "analytical");
  }

  // MXFP4: 6 blocks covering e8m0 scale edge cases (0, 1, 2, 127, 128, 129) and all 16 FP4 nibbles
  {
    const uint8_t exps[6] = {0, 1, 2, 127, 128, 129};
    const float scales[6] = {bitsf(0x00200000u), bitsf(0x00400000u), bitsf(0x00800000u), 0.5f, 1.0f, 2.0f};
    uint8_t blks[6 * 17] = {};
    float exp[6 * 32], got[6 * 32];
    for (int b = 0; b < 6; b++) {
      uint8_t* p = blks + b * 17;
      p[0] = exps[b];
      for (int j = 0; j < 16; j++) {
        uint8_t lo = (uint8_t)j;
        uint8_t hi = (uint8_t)(15 - j);
        p[1 + j] = (uint8_t)(lo | (hi << 4));
        exp[b * 32 + j] = kFP4[lo] * scales[b];
        exp[b * 32 + j + 16] = kFP4[hi] * scales[b];
      }
    }
    ref::dequant_row(QType::MXFP4, blks, got, 6 * 32);
    fails += check_exact(QType::MXFP4, got, exp, 6 * 32, "analytical-e8m0");
  }

  // IQ4_NL (d = 0.25f, all 16 LUT entries low & high)
  {
    uint8_t blk[18] = {};
    wr16(blk, 0x3400);  // 0.25f
    float exp[32], got[32];
    for (int j = 0; j < 16; j++) {
      blk[2 + j] = (uint8_t)(j | ((15 - j) << 4));
      exp[j] = 0.25f * kIQ4NL[j];
      exp[j + 16] = 0.25f * kIQ4NL[15 - j];
    }
    ref::dequant_row(QType::IQ4_NL, blk, got, 32);
    fails += check_exact(QType::IQ4_NL, got, exp, 32, "analytical");
  }

  // Q1_0 (d = 1.5f, alternating 0xAA bits -> even=-1.5, odd=+1.5)
  {
    uint8_t blk[18] = {};
    wr16(blk, 0x3E00);  // 1.5f
    memset(blk + 2, 0xAA, 16);
    float exp[128], got[128];
    for (int j = 0; j < 128; j++) exp[j] = (j & 1) ? 1.5f : -1.5f;
    ref::dequant_row(QType::Q1_0, blk, got, 128);
    fails += check_exact(QType::Q1_0, got, exp, 128, "analytical");
  }

  // Q2_K (d = 0.5f, dmin = 0.25f, uniform scales=0x12 => dl=1.0, ml=0.25, qs[k]=0xE4 => 0,1,2,3 across shifts)
  {
    uint8_t blk[84] = {};
    memset(blk, 0x12, 16);       // sc: low=2 -> dl=1.0, high=1 -> ml=0.25
    memset(blk + 16, 0xE4, 64);  // 0b11_10_01_00: shift 0->0, 2->1, 4->2, 6->3
    wr16(blk + 80, 0x3800);      // d = 0.5f
    wr16(blk + 82, 0x3400);      // mn = 0.25f
    float exp[256], got[256];
    for (int n0 = 0; n0 < 256; n0 += 128)
      for (int j = 0; j < 4; j++)
        for (int l = 0; l < 32; l++) exp[n0 + j * 32 + l] = 1.0f * (float)j - 0.25f;
    ref::dequant_row(QType::Q2_K, blk, got, 256);
    fails += check_exact(QType::Q2_K, got, exp, 256, "analytical");
  }

  // Q3_K (d = 0.25f, all hmask=0xFF so high bit=1 (no -4), all scales=34 (sc-32=+2 => dl=0.5), qs=0xE4)
  {
    uint8_t blk[110] = {};
    memset(blk, 0xFF, 32);       // hmask all 1
    memset(blk + 32, 0xE4, 64);  // shift 0->0, 2->1, 4->2, 6->3
    // Pack 16 scales all equal to 34 = 0b10_0010 (low4=2, high2=2):
    // a0/a1 = 0x22222222, tmp = 0xAAAAAAAA
    wr32(blk + 96, 0x22222222u);
    wr32(blk + 100, 0x22222222u);
    wr32(blk + 104, 0xAAAAAAAAu);
    wr16(blk + 108, 0x3400);  // d_all = 0.25f
    float exp[256], got[256];
    for (int n0 = 0; n0 < 256; n0 += 128)
      for (int j = 0; j < 4; j++)
        for (int l = 0; l < 32; l++) exp[n0 + j * 32 + l] = 0.5f * (float)j;
    ref::dequant_row(QType::Q3_K, blk, got, 256);
    fails += check_exact(QType::Q3_K, got, exp, 256, "analytical");
  }

  // Q4_K (d = 0.5f, mn = 0.25f, all 8 sub-blocks scale=2 -> d=1.0, min=4 -> m=1.0, qs[k]=0x73 => lo=3, hi=7)
  {
    uint8_t blk[144] = {};
    wr16(blk, 0x3800);      // d = 0.5f
    wr16(blk + 2, 0x3400);  // mn = 0.25f
    for (int i = 0; i < 4; i++) { blk[4 + i] = 2; blk[8 + i] = 4; blk[12 + i] = 0x42; }
    memset(blk + 16, 0x73, 128);
    float exp[256], got[256];
    for (int j = 0; j < 256; j += 64) {
      for (int l = 0; l < 32; l++) exp[j + l] = 1.0f * 3.0f - 1.0f;
      for (int l = 0; l < 32; l++) exp[j + 32 + l] = 1.0f * 7.0f - 1.0f;
    }
    ref::dequant_row(QType::Q4_K, blk, got, 256);
    fails += check_exact(QType::Q4_K, got, exp, 256, "analytical");
  }

  // Q5_K (same scales as Q4_K, qh all 0xFF => +16 on every element, qs=0x73 => lo=19, hi=23)
  {
    uint8_t blk[176] = {};
    wr16(blk, 0x3800);      // d = 0.5f
    wr16(blk + 2, 0x3400);  // mn = 0.25f
    for (int i = 0; i < 4; i++) { blk[4 + i] = 2; blk[8 + i] = 4; blk[12 + i] = 0x42; }
    memset(blk + 16, 0xFF, 32);  // qh all 1
    memset(blk + 48, 0x73, 128);
    float exp[256], got[256];
    for (int j = 0; j < 256; j += 64) {
      for (int l = 0; l < 32; l++) exp[j + l] = 1.0f * 19.0f - 1.0f;
      for (int l = 0; l < 32; l++) exp[j + 32 + l] = 1.0f * 23.0f - 1.0f;
    }
    ref::dequant_row(QType::Q5_K, blk, got, 256);
    fails += check_exact(QType::Q5_K, got, exp, 256, "analytical");
  }

  // Q6_K (d = 0.25f, sc[i] = 2, ql = 0x52 => lo=2, hi=5; qh = 0xE4 => 0,1,2,3 -> q1=2-32=-30, q2=18-32=-14, q3=37-32=5, q4=53-32=21)
  {
    uint8_t blk[210] = {};
    memset(blk, 0x52, 128);        // ql
    memset(blk + 128, 0xE4, 64);   // qh
    memset(blk + 192, 2, 16);      // sc = +2
    wr16(blk + 208, 0x3400);       // d = 0.25f
    float exp[256], got[256];
    for (int h = 0; h < 2; h++)
      for (int l = 0; l < 32; l++) {
        exp[h * 128 + l] = 0.25f * 2 * (-30);
        exp[h * 128 + l + 32] = 0.25f * 2 * (-14);
        exp[h * 128 + l + 64] = 0.25f * 2 * 5;
        exp[h * 128 + l + 96] = 0.25f * 2 * 21;
      }
    ref::dequant_row(QType::Q6_K, blk, got, 256);
    fails += check_exact(QType::Q6_K, got, exp, 256, "analytical");
  }

  // IQ1_S (d = 0.5f, qh = 0x9000 => delta=-0.125, ls=1 => dl=1.5, qs=7 => grid[7])
  {
    uint8_t blk[50] = {};
    wr16(blk, 0x3800);
    memset(blk + 2, 7, 32);
    for (int ib = 0; ib < 8; ib++) wr16(blk + 34 + 2 * ib, 0x9000);
    const int8_t* g = (const int8_t*)&kIQ1S[7];
    float exp[256], got[256];
    for (int i = 0; i < 32; i++)
      for (int j = 0; j < 8; j++) exp[i * 8 + j] = 1.5f * (g[j] - 0.125f);
    ref::dequant_row(QType::IQ1_S, blk, got, 256);
    fails += check_exact(QType::IQ1_S, got, exp, 256, "analytical");
  }

  // IQ1_M (d = 0.5f encoded across top nibbles of sc[0..3]: 0x0,0x0,0x8,0x3; ls=0 => dl=0.5; qh=0x80 => l even delta=+0.125, l odd delta=-0.125; qs=5)
  {
    uint8_t blk[56] = {};
    memset(blk, 5, 32);
    memset(blk + 32, 0x80, 16);  // low nib=0 (delta=+0.125), high nib=8 (delta=-0.125)
    wr16(blk + 48, 0x0000);
    wr16(blk + 50, 0x0000);
    wr16(blk + 52, 0x8000);
    wr16(blk + 54, 0x3000);      // du = 0x3800 = 0.5f
    const int8_t* g = (const int8_t*)&kIQ1S[5];
    float exp[256], got[256];
    for (int i = 0; i < 32; i++) {
      float delta = (i & 1) ? -0.125f : 0.125f;
      for (int j = 0; j < 8; j++) exp[i * 8 + j] = 0.5f * (g[j] + delta);
    }
    ref::dequant_row(QType::IQ1_M, blk, got, 256);
    fails += check_exact(QType::IQ1_M, got, exp, 256, "analytical");
  }

  // IQ2_XXS (d = 1.0f, a1 = 0x20000000 => scale=2 -> db = 1.0*(0.5+2)*0.25 = 0.625, sign idx=0, grid idx=11)
  {
    uint8_t blk[66] = {};
    wr16(blk, 0x3C00);
    for (int ib = 0; ib < 8; ib++) {
      memset(blk + 2 + 8 * ib, 11, 4);
      wr32(blk + 2 + 8 * ib + 4, 0x20000000u);
    }
    const uint8_t* g = (const uint8_t*)&kIQ2XXS[11];
    const uint8_t sg = kSigns[0];
    float exp[256], got[256];
    for (int i = 0; i < 32; i++)
      for (int j = 0; j < 8; j++) exp[i * 8 + j] = 0.625f * g[j] * (sg & (1 << j) ? -1.f : 1.f);
    ref::dequant_row(QType::IQ2_XXS, blk, got, 256);
    fails += check_exact(QType::IQ2_XXS, got, exp, 256, "analytical");
  }

  // IQ2_XS (d = 1.0f, scales=0x31 => db0=0.375, db1=0.875, w = 13 | (5<<9) => grid[13], kSigns[5])
  {
    uint8_t blk[74] = {};
    wr16(blk, 0x3C00);
    uint16_t w = (uint16_t)(13 | (5 << 9));
    for (int i = 0; i < 32; i++) wr16(blk + 2 + 2 * i, w);
    memset(blk + 66, 0x31, 8);
    const uint8_t* g = (const uint8_t*)&kIQ2XS[13];
    const uint8_t sg = kSigns[5];
    float exp[256], got[256];
    for (int ib = 0; ib < 8; ib++)
      for (int l = 0; l < 4; l++) {
        float db = l < 2 ? 0.375f : 0.875f;
        for (int j = 0; j < 8; j++) exp[(ib * 4 + l) * 8 + j] = db * g[j] * (sg & (1 << j) ? -1.f : 1.f);
      }
    ref::dequant_row(QType::IQ2_XS, blk, got, 256);
    fails += check_exact(QType::IQ2_XS, got, exp, 256, "analytical");
  }

  // IQ2_S (d = 1.0f, scales=0x13 => db0=0.875, db1=0.375, qs=17, qh=0x55 => high=1 => idx=273, signs=0x5A)
  {
    uint8_t blk[82] = {};
    wr16(blk, 0x3C00);
    memset(blk + 2, 17, 32);
    memset(blk + 34, 0x5A, 32);
    memset(blk + 66, 0x55, 8);
    memset(blk + 74, 0x13, 8);
    const uint8_t* g = (const uint8_t*)&kIQ2S[273];
    float exp[256], got[256];
    for (int ib = 0; ib < 8; ib++)
      for (int l = 0; l < 4; l++) {
        float db = l < 2 ? 0.875f : 0.375f;
        for (int j = 0; j < 8; j++) exp[(ib * 4 + l) * 8 + j] = db * g[j] * (0x5A & (1 << j) ? -1.f : 1.f);
      }
    ref::dequant_row(QType::IQ2_S, blk, got, 256);
    fails += check_exact(QType::IQ2_S, got, exp, 256, "analytical");
  }

  // IQ3_XXS (d = 0.5f, aux = 0x10000000 => scale=1 -> db = 0.5*(0.5+1)*0.5 = 0.375, sign idx=0, qs=19)
  {
    uint8_t blk[98] = {};
    wr16(blk, 0x3800);
    memset(blk + 2, 19, 64);
    for (int ib = 0; ib < 8; ib++) wr32(blk + 66 + 4 * ib, 0x10000000u);
    const uint8_t* g = (const uint8_t*)&kIQ3XXS[19];
    const uint8_t sg = kSigns[0];
    float exp[256], got[256];
    for (int i = 0; i < 32; i++) {
      for (int j = 0; j < 4; j++) exp[i * 8 + j] = 0.375f * g[j] * (sg & (1 << j) ? -1.f : 1.f);
      for (int j = 0; j < 4; j++) exp[i * 8 + j + 4] = 0.375f * g[j] * (sg & (1 << (j + 4)) ? -1.f : 1.f);
    }
    ref::dequant_row(QType::IQ3_XXS, blk, got, 256);
    fails += check_exact(QType::IQ3_XXS, got, exp, 256, "analytical");
  }

  // IQ3_S (d = 0.5f, scales=0x11 => sc=1 -> db = 0.5*3*0.25 = 0.375, qs=23, qh=0xFF => idx=279, signs=0x3C)
  {
    uint8_t blk[110] = {};
    wr16(blk, 0x3800);
    memset(blk + 2, 23, 64);
    memset(blk + 66, 0xFF, 8);
    memset(blk + 74, 0x3C, 32);
    memset(blk + 106, 0x11, 4);
    const uint8_t* g = (const uint8_t*)&kIQ3S[279];
    float exp[256], got[256];
    for (int i = 0; i < 32; i++) {
      for (int j = 0; j < 4; j++) exp[i * 8 + j] = 0.375f * g[j] * (0x3C & (1 << j) ? -1.f : 1.f);
      for (int j = 0; j < 4; j++) exp[i * 8 + j + 4] = 0.375f * g[j] * (0x3C & (1 << (j + 4)) ? -1.f : 1.f);
    }
    ref::dequant_row(QType::IQ3_S, blk, got, 256);
    fails += check_exact(QType::IQ3_S, got, exp, 256, "analytical");
  }

  return fails;
}

// ----------------------------------------------------------------------------------------------------------------
// 2. Deterministic multi-block 0-ULP IEEE-754 bit-exact digest checks across all 19 types
// ----------------------------------------------------------------------------------------------------------------
struct GoldenDigest {
  QType type;
  uint64_t fnv64;
};

static const GoldenDigest kGoldenDigests[] = {
    {QType::F32, 0x93e79e66939daa41ull},
    {QType::F16, 0x00809b677ee3707cull},
    {QType::BF16, 0xad370c91cc5f8e5eull},
    {QType::Q8_0, 0x87685d1a902fc901ull},
    {QType::Q2_K, 0xa02d08c8c0247ef5ull},
    {QType::Q3_K, 0x0e6b662ee4ca1894ull},
    {QType::Q4_K, 0xa1ef18748847030dull},
    {QType::Q5_K, 0xea9f506b697ed801ull},
    {QType::Q6_K, 0xd38659738d226873ull},
    {QType::IQ1_S, 0x451d40da94a7322dull},
    {QType::IQ1_M, 0x87c273c99845ed1cull},
    {QType::IQ2_XXS, 0xcd1db7f8fabf237aull},
    {QType::IQ2_XS, 0xfae7356431e1fc10ull},
    {QType::IQ2_S, 0x784cab156a09c3c7ull},
    {QType::IQ3_XXS, 0xe2991e348c3db98full},
    {QType::IQ3_S, 0x0f8ee9a225095ae5ull},
    {QType::IQ4_NL, 0xbf5f804f3ca2c9b3ull},
    {QType::MXFP4, 0x22e108fa32262478ull},
    {QType::Q1_0, 0xb4595ae64cbe2ca5ull},
};

static int test_golden_digests() {
  int fails = 0;
  printf("deterministic multi-block 0-ULP golden digests (19 types):\n");
  for (const auto& g : kGoldenDigests) {
    const int64_t n_blocks = (ms::q::block_elems(g.type) == 1) ? 256 : 4;
    const int64_t n = n_blocks * ms::q::block_elems(g.type);
    auto blocks = det_blocks(g.type, n_blocks, 0x5EED1234ull + (uint64_t)(int)g.type);
    std::vector<float> y((size_t)n);
    ref::dequant_row(g.type, blocks.data(), y.data(), n);
    bool all_finite = true;
    for (float v : y) if (!std::isfinite(v)) { all_finite = false; break; }
    uint64_t got_hash = fnv1a_bits(y.data(), n);
    bool ok = all_finite && (got_hash == g.fnv64);
    if (!ok) {
      fprintf(stderr, "  MISMATCH %-8s finite=%d got=0x%016llxULL exp=0x%016llxULL\n",
              ms::q::type_name(g.type), (int)all_finite,
              (unsigned long long)got_hash, (unsigned long long)g.fnv64);
      fails++;
    } else {
      printf("  %-8s %-24s n=%-5lld 0-ULP digest=0x%016llx\n",
             ms::q::type_name(g.type), "multi-block", (long long)n, (unsigned long long)got_hash);
    }
  }
  return fails;
}

static int test_matvec_ref() {
  int fails = 0;
  printf("matvec_ref sanity (MXFP4, Q8_0, F32):\n");
  // MXFP4 2x32 matrix * x[32] = {1.0f}
  {
    uint8_t W[2 * 17] = {};
    W[0] = 128;  // d = 1.0f; nibbles 0x21 -> lo=1 (1.0), hi=2 (2.0); sum = 16*1 + 16*2 = 48.0
    memset(W + 1, 0x21, 16);
    W[17] = 127;  // d = 0.5f; nibbles 0xA3 -> lo=3 (3.0), hi=10 (-2.0); sum = 0.5*(16*3 + 16*(-2)) = 8.0
    memset(W + 18, 0xA3, 16);
    std::vector<float> x(32, 1.0f);
    float y[2] = {};
    ref::matvec_ref(QType::MXFP4, W, 2, 32, x.data(), y);
    const float exp[2] = {48.0f, 8.0f};
    fails += check_exact(QType::MXFP4, y, exp, 2, "matvec_ref");
  }
  return fails;
}

// ----------------------------------------------------------------------------------------------------------------
// 3. Exhaustive 0-ULP bit-exact verification of branchless ALU replacements for Q1_0 and IQ2 sign LUTs
// ----------------------------------------------------------------------------------------------------------------
static inline uint32_t alu_iq2_sign_word(uint32_t s8, int word) {
  const uint32_t b0 = (s8 >> (2 * word)) & 1u;
  const uint32_t b1 = (s8 >> (2 * word + 1)) & 1u;
  return (b0 << 15) | (b1 << 31);
}

static inline float alu_sign_xor_f32(float v, uint32_t bit) {
  return bitsf(fbits(v) ^ ((bit & 1u) << 31));
}

static int test_q1_0_and_iq2_alu_lut_exact() {
  int fails = 0;
  printf("exhaustive ALU vs LUT 0-ULP verification (Q1_0 1024 words, IQ2 512 words, dot_raw):\n");

  // 3a. Exhaustive Q_Q1_0_GRID_HALF_VALUES (all 256 byte entries = 1,024 uint32 words)
  {
    static const uint32_t kQ1_0GridH[1024] = {Q_Q1_0_GRID_HALF_VALUES};
    int bad = 0;
    for (uint32_t q = 0; q < 256; q++) {
      const uint32_t nq = ~q;
      for (int w = 0; w < 4; w++) {
        const uint16_t h0 = (uint16_t)(0x3c00u ^ (((nq >> (2 * w)) & 1u) << 15));
        const uint16_t h1 = (uint16_t)(0x3c00u ^ (((nq >> (2 * w + 1)) & 1u) << 15));
        const uint32_t got = (uint32_t)h0 | ((uint32_t)h1 << 16);
        const uint32_t exp = kQ1_0GridH[4 * q + w];
        if (got != exp) {
          if (bad < 3) {
            fprintf(stderr, "  MISMATCH Q_Q1_0_GRID_HALF_VALUES [q=%u w=%d]: got=0x%08x exp=0x%08x\n",
                    q, w, got, exp);
          }
          bad++;
        }
      }
    }
    printf("  %-8s %-24s n=%-5d %s\n", "Q1_0", "gridh-1024-words", 1024, bad ? "MISMATCH" : "0-ULP exact");
    fails += bad ? 1 : 0;

    // Also verify FP32 sign-bit XOR on d matches d * float(half(gridh)) across edge-case scales
    // (positive, negative, +0.0, -0.0, subnormal, max finite half).
    const uint16_t edge_scales[6] = {0x3C00, 0xBC00, 0x0000, 0x8000, 0x0001, 0x7BFF};
    int bad_deq = 0;
    for (uint16_t dh : edge_scales) {
      const float d = ref::fp16_to_f32(dh);
      for (uint32_t q = 0; q < 256; q++) {
        const uint32_t nq = ~q;
        for (int j = 0; j < 8; j++) {
          const uint32_t word = kQ1_0GridH[4 * q + (j >> 1)];
          const uint16_t hh = (uint16_t)((word >> (16 * (j & 1))) & 0xFFFFu);
          const float exp = d * ref::fp16_to_f32(hh);
          const float got = alu_sign_xor_f32(d, nq >> j);
          if (fbits(got) != fbits(exp)) {
            if (bad_deq < 3) {
              fprintf(stderr, "  MISMATCH Q1_0 deq sign-XOR [d=0x%04x q=%u j=%d]: got=0x%08x exp=0x%08x\n",
                      dh, q, j, fbits(got), fbits(exp));
            }
            bad_deq++;
          }
        }
      }
    }
    printf("  %-8s %-24s n=%-5d %s\n", "Q1_0", "deq-sign-xor-edges", 6 * 256 * 8, bad_deq ? "MISMATCH" : "0-ULP exact");
    fails += bad_deq ? 1 : 0;
  }

  // 3b. Exhaustive Q_IQ2_SIGNH_VALUES (all 128 7-bit indices = 512 uint32 words)
  {
    static const uint32_t kIQ2SignH[512] = {Q_IQ2_SIGNH_VALUES};
    int bad = 0;
    for (uint32_t s7 = 0; s7 < 128; s7++) {
      const uint32_t s8 = s7 | (((uint32_t)__builtin_popcount(s7) & 1u) << 7);
      const uint32_t w[4] = {
          ((s8 & 1u) << 15) | ((s8 & 2u) << 30),
          ((s8 & 4u) << 13) | ((s8 & 8u) << 28),
          ((s8 & 16u) << 11) | ((s8 & 32u) << 26),
          ((s8 & 64u) << 9) | ((s8 & 128u) << 24),
      };
      if (s8 != kSigns[s7]) bad++;
      for (int k = 0; k < 4; k++) {
        const uint32_t exp = kIQ2SignH[4 * s7 + k];
        if (w[k] != exp || w[k] != alu_iq2_sign_word(s8, k)) {
          if (bad < 3) {
            fprintf(stderr, "  MISMATCH Q_IQ2_SIGNH_VALUES [s7=%u k=%d]: got=0x%08x exp=0x%08x\n",
                    s7, k, w[k], exp);
          }
          bad++;
        }
      }
    }
    printf("  %-8s %-24s n=%-5d %s\n", "IQ2", "signh-512-words", 512, bad ? "MISMATCH" : "0-ULP exact");
    fails += bad ? 1 : 0;
  }

  // 3c. QB_Q1_0::deq and QB_Q1_0::dot_raw sign-XOR accumulation vs baseline LUT+FMA and ref::dequant_row
  {
    static const uint32_t kQ1_0GridH[1024] = {Q_Q1_0_GRID_HALF_VALUES};
    const int64_t n_blocks = 8;
    const int64_t n = n_blocks * 128;
    auto blocks = det_blocks(QType::Q1_0, n_blocks, 0xCAFEBABE1234ull);
    std::vector<float> ref_w((size_t)n), alu_w((size_t)n);
    ref::dequant_row(QType::Q1_0, blocks.data(), ref_w.data(), n);

    // Deterministic activation vector including positive, negative, +0.0f, -0.0f, and subnormal values.
    SplitMix64 rng(0x13579BDF2468ACE0ull);
    std::vector<float> x((size_t)n);
    for (int64_t i = 0; i < n; i++) {
      if (i % 32 == 0) x[(size_t)i] = 0.0f;
      else if (i % 32 == 1) x[(size_t)i] = -0.0f;
      else if (i % 32 == 2) x[(size_t)i] = bitsf(0x00000001u);  // smallest positive subnormal
      else if (i % 32 == 3) x[(size_t)i] = bitsf(0x80000001u);  // smallest negative subnormal
      else x[(size_t)i] = ((int)(rng.next() & 0xFFFF) - 32768) * 0.0009765625f;
    }

    int bad_dot = 0;
    for (int64_t b = 0; b < n_blocks; b++) {
      const uint8_t* p = blocks.data() + (size_t)b * 18;
      uint16_t dh;
      memcpy(&dh, p, 2);
      const float d = ref::fp16_to_f32(dh);

      // Verify QB_Q1_0::deq ALU across all 4 sub-blocks (32 elems each)
      for (int sub = 0; sub < 4; sub++) {
        uint32_t qs;
        memcpy(&qs, p + 2 + 4 * sub, 4);
        const uint32_t nq = ~qs;
        for (int j = 0; j < 32; j++) {
          alu_w[(size_t)(b * 128 + sub * 32 + j)] = alu_sign_xor_f32(d, nq >> j);
        }

        // Compare QB_Q1_0::dot_raw ALU path vs baseline LUT+FMA path with exact (acc.x+acc.y)+(acc.z+acc.w) order
        const float* xr = x.data() + (size_t)(b * 128 + sub * 32);
        float acc_alu[4] = {};
        float acc_lut[4] = {};
        for (int c = 0; c < 4; c++) {
          const uint32_t w0 = kQ1_0GridH[4 * (qs & 0xFFu) + (c >> 1)];
          const uint16_t h0 = (uint16_t)((w0 >> (16 * (c & 1))) & 0xFFFFu);
          acc_lut[c] = ref::fp16_to_f32(h0) * xr[c];
          acc_alu[c] = alu_sign_xor_f32(xr[c], nq >> c);
        }
        for (int k = 1; k < 8; k++) {
          const uint32_t byte_val = (qs >> (8 * (k >> 1))) & 0xFFu;
          const int half_off = (k & 1) * 2;
          for (int c = 0; c < 4; c++) {
            const uint32_t wk = kQ1_0GridH[4 * byte_val + half_off + (c >> 1)];
            const uint16_t hk = (uint16_t)((wk >> (16 * (c & 1))) & 0xFFFFu);
            acc_lut[c] = std::fma(ref::fp16_to_f32(hk), xr[4 * k + c], acc_lut[c]);
            acc_alu[c] = acc_alu[c] + alu_sign_xor_f32(xr[4 * k + c], nq >> (4 * k + c));
          }
        }
        const float dot_lut = d * ((acc_lut[0] + acc_lut[1]) + (acc_lut[2] + acc_lut[3]));
        const float dot_alu = d * ((acc_alu[0] + acc_alu[1]) + (acc_alu[2] + acc_alu[3]));
        if (fbits(dot_alu) != fbits(dot_lut)) {
          if (bad_dot < 3) {
            fprintf(stderr, "  MISMATCH Q1_0 dot_raw [b=%lld sub=%d]: alu=%.9g (0x%08x) lut=%.9g (0x%08x)\n",
                    (long long)b, sub, dot_alu, fbits(dot_alu), dot_lut, fbits(dot_lut));
          }
          bad_dot++;
        }
      }
    }
    fails += check_exact(QType::Q1_0, alu_w.data(), ref_w.data(), n, "alu-deq-vs-ref");
    printf("  %-8s %-24s n=%-5lld %s\n", "Q1_0", "dot_raw-alu-vs-lut", (long long)(n_blocks * 4),
           bad_dot ? "MISMATCH" : "0-ULP exact");
    fails += bad_dot ? 1 : 0;
  }

  return fails;
}

// ----------------------------------------------------------------------------------------------------------------
// 4. Portable CPU 0-ULP verification of single-unpack Block dot_b vs direct dot for Q4_K, Q3_K, and Q2_K
//    (mirrors src/kernels/quant_blocks.h QB_Q4K / QB_Q3K / QB_Q2K and q_mv_b ks==1 / ks>1 reduction order)
// ----------------------------------------------------------------------------------------------------------------
struct Float4 { float x, y, z, w; };
struct Half4 { _Float16 x, y, z, w; };

static inline Float4 to_f4(Half4 h) { return {(float)h.x, (float)h.y, (float)h.z, (float)h.w}; }
static inline Half4 to_h4(Float4 f) { return {(_Float16)f.x, (_Float16)f.y, (_Float16)f.z, (_Float16)f.w}; }
static inline Float4 f4_load(const float* p) { return {p[0], p[1], p[2], p[3]}; }
static inline Float4 f4_add(Float4 a, Float4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
static inline Float4 f4_sub(Float4 a, float c) { return {a.x - c, a.y - c, a.z - c, a.w - c}; }
static inline float f4_dot(Float4 a, Float4 b) { return ((a.x * b.x + a.y * b.y) + a.z * b.z) + a.w * b.w; }
static inline uint32_t q_ld32_cpu(const uint8_t* p) {
  uint16_t lo, hi;
  memcpy(&lo, p, 2);
  memcpy(&hi, p + 2, 2);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
static inline float q_ldh_cpu(const uint8_t* p) {
  uint16_t h;
  memcpy(&h, p, 2);
  return ref::fp16_to_f32(h);
}
static inline Float4 q_u8x4_cpu(uint32_t v) {
  return {(float)(v & 0xFFu), (float)((v >> 8) & 0xFFu), (float)((v >> 16) & 0xFFu), (float)((v >> 24) & 0xFFu)};
}

struct CpuQ4K {
  static constexpr QType kType = QType::Q4_K;
  static constexpr int QK = 256, BB = 144, LPB = 16, X4 = 5;
  static inline int pos(int sub, int i) { return 64 * (sub >> 2) + 8 * (sub & 3) + (i >> 3) * 32 + (i & 7); }
  static inline void load_x(const float* xb, int sub, Float4* xr) {
    const float* p = xb + 64 * (sub >> 2) + 8 * (sub & 3);
    xr[0] = f4_load(p);      xr[1] = f4_load(p + 4);
    xr[2] = f4_load(p + 32); xr[3] = f4_load(p + 36);
    const Float4 one = {1.f, 1.f, 1.f, 1.f};
    xr[4] = {f4_dot(f4_add(xr[0], xr[1]), one), f4_dot(f4_add(xr[2], xr[3]), one), 0.f, 0.f};
  }
  static inline void scales_pair(const uint8_t* b, int j, float& s0, float& m0, float& s1, float& m1) {
    const float d = q_ldh_cpu(b), dm = q_ldh_cpu(b + 2);
    const uint32_t w0 = q_ld32_cpu(b + 4), w1 = q_ld32_cpu(b + 8);
    if (j < 2) {
      const uint32_t sh = (uint32_t)(16 * j);
      s0 = d  * (float)((w0 >> sh) & 63u);
      s1 = d  * (float)((w0 >> (sh + 8u)) & 63u);
      m0 = dm * (float)((w1 >> sh) & 63u);
      m1 = dm * (float)((w1 >> (sh + 8u)) & 63u);
    } else {
      const uint32_t w2 = q_ld32_cpu(b + 12);
      const uint32_t sh = (uint32_t)(16 * (j - 2));
      const uint32_t a0 = (w2 >> sh) & 0xFFu, a1 = (w2 >> (sh + 8u)) & 0xFFu;
      s0 = d  * (float)((a0 & 0xFu) | (((w0 >> (sh + 6u)) & 3u) << 4));
      s1 = d  * (float)((a1 & 0xFu) | (((w0 >> (sh + 14u)) & 3u) << 4));
      m0 = dm * (float)((a0 >> 4)   | (((w1 >> (sh + 6u)) & 3u) << 4));
      m1 = dm * (float)((a1 >> 4)   | (((w1 >> (sh + 14u)) & 3u) << 4));
    }
  }
  struct Block { Half4 q[4]; float s0, m0, s1, m1; };
  static inline Block unpack(const uint8_t* b, int sub) {
    const int j = sub >> 2, l0 = 8 * (sub & 3);
    const uint32_t ql0 = q_ld32_cpu(b + 16 + 32 * j + l0);
    const uint32_t ql1 = q_ld32_cpu(b + 20 + 32 * j + l0);
    float s0, m0, s1, m1;
    scales_pair(b, j, s0, m0, s1, m1);
    return {{to_h4(q_u8x4_cpu(ql0 & 0x0F0F0F0Fu)), to_h4(q_u8x4_cpu(ql1 & 0x0F0F0F0Fu)),
             to_h4(q_u8x4_cpu((ql0 >> 4) & 0x0F0F0F0Fu)), to_h4(q_u8x4_cpu((ql1 >> 4) & 0x0F0F0F0Fu))},
            s0, m0, s1, m1};
  }
  static inline void deq_from_block(const Block& u, float* out16) {
    const Float4 q0 = to_f4(u.q[0]), q1 = to_f4(u.q[1]), q2 = to_f4(u.q[2]), q3 = to_f4(u.q[3]);
    const float qv[16] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w,
                          q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w};
    for (int i = 0; i < 8; i++) out16[i] = u.s0 * qv[i] - u.m0;
    for (int i = 8; i < 16; i++) out16[i] = u.s1 * qv[i] - u.m1;
  }
  static inline float dot(const uint8_t* b, int sub, const Float4* xr) {
    const int j = sub >> 2, l0 = 8 * (sub & 3);
    const uint32_t ql0 = q_ld32_cpu(b + 16 + 32 * j + l0);
    const uint32_t ql1 = q_ld32_cpu(b + 20 + 32 * j + l0);
    float s0, m0, s1, m1;
    scales_pair(b, j, s0, m0, s1, m1);
    const float d0 = f4_dot(q_u8x4_cpu(ql0 & 0x0F0F0F0Fu), xr[0]) +
                     f4_dot(q_u8x4_cpu(ql1 & 0x0F0F0F0Fu), xr[1]);
    const float d1 = f4_dot(q_u8x4_cpu((ql0 >> 4) & 0x0F0F0F0Fu), xr[2]) +
                     f4_dot(q_u8x4_cpu((ql1 >> 4) & 0x0F0F0F0Fu), xr[3]);
    return (s0 * d0 - m0 * xr[4].x) + (s1 * d1 - m1 * xr[4].y);
  }
  static inline float dot_b(const Block& u, const Float4* xr, float acc) {
    const float d0 = f4_dot(to_f4(u.q[0]), xr[0]) + f4_dot(to_f4(u.q[1]), xr[1]);
    const float d1 = f4_dot(to_f4(u.q[2]), xr[2]) + f4_dot(to_f4(u.q[3]), xr[3]);
    const float term = (u.s0 * d0 - u.m0 * xr[4].x) + (u.s1 * d1 - u.m1 * xr[4].y);
    return acc + term;
  }
};

struct CpuQ3K {
  static constexpr QType kType = QType::Q3_K;
  static constexpr int QK = 256, BB = 110, LPB = 16, X4 = 4;
  static inline int pos(int sub, int i) { return 16 * sub + i; }
  static inline void load_x(const float* xb, int sub, Float4* xr) {
    const float* p = xb + 16 * sub;
    xr[0] = f4_load(p); xr[1] = f4_load(p + 4); xr[2] = f4_load(p + 8); xr[3] = f4_load(p + 12);
  }
  static inline float scale(const uint8_t* b, uint32_t sub) {
    const uint32_t lo4 = (sub & 8u) ? ((uint32_t)b[96 + (sub & 7u)] >> 4) : ((uint32_t)b[96 + (sub & 7u)] & 0xFu);
    const uint32_t hi2 = ((uint32_t)b[104 + (sub & 3u)] >> (2u * (sub >> 2))) & 3u;
    return q_ldh_cpu(b + 108) * (float)((int)(lo4 | (hi2 << 4)) - 32);
  }
  static inline Float4 unpack4(const uint8_t* qp, const uint8_t* hp, uint32_t qsh, uint32_t hsh) {
    const uint32_t ql = (q_ld32_cpu(qp) >> qsh) & 0x03030303u;
    const uint32_t hm = ((q_ld32_cpu(hp) >> hsh) & 0x01010101u) << 2;
    return f4_sub(q_u8x4_cpu(ql | hm), 4.f);
  }
  struct Block { Half4 q[4]; float dl; };
  static inline Block unpack(const uint8_t* b, int sub) {
    const uint32_t qsh = (uint32_t)(sub & 6), hsh = (uint32_t)(sub >> 1);
    const uint8_t* qp = b + 32 + 32 * (sub >> 3) + 16 * (sub & 1);
    const uint8_t* hp = b + 16 * (sub & 1);
    return {{to_h4(unpack4(qp, hp, qsh, hsh)), to_h4(unpack4(qp + 4, hp + 4, qsh, hsh)),
             to_h4(unpack4(qp + 8, hp + 8, qsh, hsh)), to_h4(unpack4(qp + 12, hp + 12, qsh, hsh))},
            scale(b, (uint32_t)sub)};
  }
  static inline void deq_from_block(const Block& u, float* out16) {
    for (int k = 0; k < 4; k++) {
      const Float4 q = to_f4(u.q[k]);
      out16[4 * k + 0] = u.dl * q.x;
      out16[4 * k + 1] = u.dl * q.y;
      out16[4 * k + 2] = u.dl * q.z;
      out16[4 * k + 3] = u.dl * q.w;
    }
  }
  static inline float dot(const uint8_t* b, int sub, const Float4* xr) {
    const uint32_t qsh = (uint32_t)(sub & 6), hsh = (uint32_t)(sub >> 1);
    const uint8_t* qp = b + 32 + 32 * (sub >> 3) + 16 * (sub & 1);
    const uint8_t* hp = b + 16 * (sub & 1);
    const float d0 = f4_dot(unpack4(qp, hp, qsh, hsh), xr[0]);
    const float d1 = f4_dot(unpack4(qp + 4, hp + 4, qsh, hsh), xr[1]);
    const float d2 = f4_dot(unpack4(qp + 8, hp + 8, qsh, hsh), xr[2]);
    const float d3 = f4_dot(unpack4(qp + 12, hp + 12, qsh, hsh), xr[3]);
    const float dl = scale(b, (uint32_t)sub);
    const float s = ((d0 + d1) + d2) + d3;
    return dl * s;
  }
  static inline float dot_b(const Block& u, const Float4* xr, float acc) {
    const float d0 = f4_dot(to_f4(u.q[0]), xr[0]);
    const float d1 = f4_dot(to_f4(u.q[1]), xr[1]);
    const float d2 = f4_dot(to_f4(u.q[2]), xr[2]);
    const float d3 = f4_dot(to_f4(u.q[3]), xr[3]);
    const float s = ((d0 + d1) + d2) + d3;
    const float prod = u.dl * s;
    return acc + prod;
  }
};

struct CpuQ2K {
  static constexpr QType kType = QType::Q2_K;
  static constexpr int QK = 256, BB = 84, LPB = 16, X4 = 5;
  static inline int pos(int sub, int i) { return 16 * sub + i; }
  static inline void load_x(const float* xb, int sub, Float4* xr) {
    const float* p = xb + 16 * sub;
    xr[0] = f4_load(p); xr[1] = f4_load(p + 4); xr[2] = f4_load(p + 8); xr[3] = f4_load(p + 12);
    const Float4 sum = f4_add(f4_add(xr[0], xr[1]), f4_add(xr[2], xr[3]));
    xr[4] = {f4_dot(sum, {1.f, 1.f, 1.f, 1.f}), 0.f, 0.f, 0.f};
  }
  struct Block { Half4 q[4]; float dl, ml; };
  static inline Block unpack(const uint8_t* b, int sub) {
    const uint32_t sb = b[sub], sh = (uint32_t)(sub & 6);
    const uint8_t* qp = b + 16 + 32 * (sub >> 3) + 16 * (sub & 1);
    return {{to_h4(q_u8x4_cpu((q_ld32_cpu(qp)      >> sh) & 0x03030303u)),
             to_h4(q_u8x4_cpu((q_ld32_cpu(qp + 4)  >> sh) & 0x03030303u)),
             to_h4(q_u8x4_cpu((q_ld32_cpu(qp + 8)  >> sh) & 0x03030303u)),
             to_h4(q_u8x4_cpu((q_ld32_cpu(qp + 12) >> sh) & 0x03030303u))},
            q_ldh_cpu(b + 80) * (float)(sb & 0xFu), q_ldh_cpu(b + 82) * (float)(sb >> 4)};
  }
  static inline void deq_from_block(const Block& u, float* out16) {
    for (int k = 0; k < 4; k++) {
      const Float4 q = to_f4(u.q[k]);
      out16[4 * k + 0] = u.dl * q.x - u.ml;
      out16[4 * k + 1] = u.dl * q.y - u.ml;
      out16[4 * k + 2] = u.dl * q.z - u.ml;
      out16[4 * k + 3] = u.dl * q.w - u.ml;
    }
  }
  static inline float dot(const uint8_t* b, int sub, const Float4* xr) {
    const uint32_t sb = b[sub], sh = (uint32_t)(sub & 6);
    const uint8_t* qp = b + 16 + 32 * (sub >> 3) + 16 * (sub & 1);
    const float d0 = f4_dot(q_u8x4_cpu((q_ld32_cpu(qp)      >> sh) & 0x03030303u), xr[0]);
    const float d1 = f4_dot(q_u8x4_cpu((q_ld32_cpu(qp + 4)  >> sh) & 0x03030303u), xr[1]);
    const float d2 = f4_dot(q_u8x4_cpu((q_ld32_cpu(qp + 8)  >> sh) & 0x03030303u), xr[2]);
    const float d3 = f4_dot(q_u8x4_cpu((q_ld32_cpu(qp + 12) >> sh) & 0x03030303u), xr[3]);
    const float dl = q_ldh_cpu(b + 80) * (float)(sb & 0xFu);
    const float ml = q_ldh_cpu(b + 82) * (float)(sb >> 4);
    const float s = ((d0 + d1) + d2) + d3;
    return dl * s - ml * xr[4].x;
  }
  static inline float dot_b(const Block& u, const Float4* xr, float acc) {
    const float d0 = f4_dot(to_f4(u.q[0]), xr[0]);
    const float d1 = f4_dot(to_f4(u.q[1]), xr[1]);
    const float d2 = f4_dot(to_f4(u.q[2]), xr[2]);
    const float d3 = f4_dot(to_f4(u.q[3]), xr[3]);
    const float s = ((d0 + d1) + d2) + d3;
    const float term = u.dl * s - u.ml * xr[4].x;
    return acc + term;
  }
};

template <typename Q>
static int verify_kquant_dot_b(int q_min, int q_max, uint64_t seed) {
  int fails = 0;

  // 1. Exhaustive half round-trip check across all integer quant values
  for (int qv = q_min; qv <= q_max; qv++) {
    const float f = (float)qv;
    const float rt = (float)(_Float16)f;
    if (fbits(rt) != fbits(f)) {
      fprintf(stderr, "  MISMATCH %s half-roundtrip q=%d: got=0x%08x exp=0x%08x\n",
              ms::q::type_name(Q::kType), qv, fbits(rt), fbits(f));
      fails++;
    }
  }

  // 2. Verify unpacked Block dequant matches ref::dequant_row at 0 ULP
  constexpr int R = 4, NB = 6, C = NB * Q::QK, NT = 4, BPI = 32 / Q::LPB;
  auto W = det_blocks(Q::kType, (int64_t)R * NB, seed);
  std::vector<float> ref_w((size_t)R * C), blk_w((size_t)R * C);
  for (int r = 0; r < R; r++) {
    const uint8_t* row = W.data() + (size_t)r * NB * Q::BB;
    ref::dequant_row(Q::kType, row, ref_w.data() + (size_t)r * C, C);
    for (int ib = 0; ib < NB; ib++) {
      const uint8_t* bp = row + (size_t)ib * Q::BB;
      for (int sub = 0; sub < Q::LPB; sub++) {
        const auto u = Q::unpack(bp, sub);
        float w16[16];
        Q::deq_from_block(u, w16);
        for (int i = 0; i < 16; i++) blk_w[(size_t)r * C + ib * Q::QK + Q::pos(sub, i)] = w16[i];
      }
    }
  }
  fails += check_exact(Q::kType, blk_w.data(), ref_w.data(), (int64_t)R * C, "unpack-vs-ref-dequant");

  // 3. Verify 0-ULP equivalence of single-unpack dot_b vs direct per-token dot across ks = 1, 2, 4
  SplitMix64 rng(seed ^ 0xA5A55A5Au);
  std::vector<float> X((size_t)NT * C);
  for (float& v : X) v = ((float)(int32_t)(rng.next() >> 33) / 1073741824.f) * 0.75f;

  for (int ks : {1, 2, 4}) {
    std::vector<float> y_dot((size_t)NT * R, 0.f), y_dotb((size_t)NT * R, 0.f);
    for (int r = 0; r < R; r++) {
      const uint8_t* wr = W.data() + (size_t)r * NB * Q::BB;
      float tot_dot[NT] = {}, tot_dotb[NT] = {};
      for (int kk = 0; kk < ks; kk++) {
        float lane_dot[32][NT] = {}, lane_dotb[32][NT] = {};
        for (int ib0 = kk * BPI; ib0 < NB; ib0 += ks * BPI) {
          for (int lane = 0; lane < 32; lane++) {
            const int sub = lane % Q::LPB, slot = lane / Q::LPB;
            const int ib = ib0 + slot;
            if (ib >= NB) continue;
            const uint8_t* bp = wr + (size_t)ib * Q::BB;
            const auto ub = Q::unpack(bp, sub);
            for (int t = 0; t < NT; t++) {
              Float4 xr[Q::X4];
              Q::load_x(X.data() + (size_t)t * C + (size_t)ib * Q::QK, sub, xr);
              lane_dot[lane][t] += Q::dot(bp, sub, xr);
              lane_dotb[lane][t] = Q::dot_b(ub, xr, lane_dotb[lane][t]);
            }
          }
        }
        for (int t = 0; t < NT; t++) {
          float sd = 0.f, sb = 0.f;
          for (int lane = 0; lane < 32; lane++) {
            sd += lane_dot[lane][t];
            sb += lane_dotb[lane][t];
          }
          tot_dot[t] += sd;
          tot_dotb[t] += sb;
        }
      }
      for (int t = 0; t < NT; t++) {
        y_dot[(size_t)t * R + r] = tot_dot[t];
        y_dotb[(size_t)t * R + r] = tot_dotb[t];
      }
    }
    char label[32];
    snprintf(label, sizeof(label), "dot_b-vs-dot (ks=%d)", ks);
    fails += check_exact(Q::kType, y_dotb.data(), y_dot.data(), (int64_t)NT * R, label);

    // Cross-check against ref::matvec_ref (tests/ref/dequant.cpp)
    for (int t = 0; t < NT; t++) {
      float y_ref[R] = {};
      ref::matvec_ref(Q::kType, W.data(), R, C, X.data() + (size_t)t * C, y_ref);
      for (int r = 0; r < R; r++) {
        const float diff = std::fabs(y_dotb[(size_t)t * R + r] - y_ref[r]);
        const float scale_ref = std::max(1.0f, std::fabs(y_ref[r]));
        if (!std::isfinite(y_dotb[(size_t)t * R + r]) || diff > 1e-4f * scale_ref) {
          fprintf(stderr, "  REF MISMATCH %s ks=%d t=%d r=%d: dot_b=%.9g ref=%.9g diff=%.3e\n",
                  ms::q::type_name(Q::kType), ks, t, r, y_dotb[(size_t)t * R + r], y_ref[r], diff);
          fails++;
        }
      }
    }
  }
  return fails;
}

static int test_kquant_dot_b_exact() {
  int fails = 0;
  printf("single-unpack Block dot_b vs direct dot 0-ULP checks (Q4_K, Q3_K, Q2_K):\n");
  fails += verify_kquant_dot_b<CpuQ4K>(0, 15, 0x4B000001ull);
  fails += verify_kquant_dot_b<CpuQ3K>(-4, 3, 0x3B000002ull);
  fails += verify_kquant_dot_b<CpuQ2K>(0, 3, 0x2B000003ull);
  return fails;
}


// ----------------------------------------------------------------------------------------------------------------
// 4. Portable CPU 0-ULP bit-exact tests for 2-bit IQ2_S grid packing and hoisted QDeqq (NG=2/TK=32 and NG=4/TK=64)
// ----------------------------------------------------------------------------------------------------------------
static inline uint16_t ld16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t ld32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }

static inline float f16_to_f32(uint16_t h) {
  const uint32_t s = (uint32_t)(h >> 15) << 31;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x3FFu;
  uint32_t bits;
  if (e == 0) {
    if (m == 0) {
      bits = s;
    } else {
      e = 1;
      while ((m & 0x400u) == 0) { m <<= 1; e--; }
      m &= 0x3FFu;
      bits = s | ((e + 112u) << 23) | (m << 13);
    }
  } else if (e == 31) {
    bits = s | 0x7F800000u | (m << 13);
  } else {
    bits = s | ((e + 112u) << 23) | (m << 13);
  }
  return bitsf(bits);
}

static inline float ldh(const uint8_t* p) { return f16_to_f32(ld16(p)); }

static inline uint32_t popcount32(uint32_t x) {
  x = x - ((x >> 1) & 0x55555555u);
  x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
  return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
}

static inline void pack_iq2s_2bit(const uint32_t g2s[4096], uint8_t out[2048]) {
  auto code2 = [](uint16_t h) -> uint8_t {
    if (h == 0x4800u) return 0u;
    if (h == 0x4e40u) return 1u;
    return 2u;
  };
  for (size_t i = 0; i < 2048; i++) {
    const uint32_t lo = g2s[2 * i], hi = g2s[2 * i + 1];
    out[i] = (uint8_t)(code2(lo & 0xFFFFu) | (code2(lo >> 16) << 2) |
                       (code2(hi & 0xFFFFu) << 4) | (code2(hi >> 16) << 6));
  }
}

static inline void unpack_iq2s_2bit_quad(uint8_t p, uint16_t sb, float out[4]) {
  for (int i = 0; i < 4; i++) {
    const uint16_t c = (uint16_t)((p >> (2 * i)) & 3u);
    const uint16_t hb = (c != 0u) ? ((c == 2u) ? 0x5160u : 0x4e40u) : 0x4800u;
    const uint16_t sbit = (uint16_t)(((sb << (15 - i)) & 0x8000u));
    out[i] = f16_to_f32((uint16_t)(hb ^ sbit));
  }
}

static int test_iq2s_2bit_grid_pack() {
  static const uint32_t g2s[4096] = {Q_IQ2S_GRID_HALF_VALUES};
  int fails = 0;
  for (int i = 0; i < 4096; i++) {
    uint16_t h0 = (uint16_t)(g2s[i] & 0xFFFFu);
    uint16_t h1 = (uint16_t)(g2s[i] >> 16);
    auto valid = [](uint16_t h) { return h == 0x4800u || h == 0x4e40u || h == 0x5160u; };
    if (!valid(h0) || !valid(h1)) {
      fprintf(stderr, "  IQ2_S grid unexpected half at word %d: 0x%04x 0x%04x\n", i, h0, h1);
      fails++;
      break;
    }
  }
  uint8_t packed[2048];
  pack_iq2s_2bit(g2s, packed);
  int bad = 0;
  for (int idx = 0; idx < 1024; idx++) {
    for (int hf = 0; hf < 2; hf++) {
      const uint8_t p = packed[2 * idx + hf];
      const uint32_t w0 = g2s[4 * idx + 2 * hf];
      const uint32_t w1 = g2s[4 * idx + 2 * hf + 1];
      const uint16_t exp[4] = {(uint16_t)(w0 & 0xFFFFu), (uint16_t)(w0 >> 16),
                               (uint16_t)(w1 & 0xFFFFu), (uint16_t)(w1 >> 16)};
      for (int i = 0; i < 4; i++) {
        const uint16_t c = (uint16_t)((p >> (2 * i)) & 3u);
        const uint16_t got = (c != 0u) ? ((c == 2u) ? 0x5160u : 0x4e40u) : 0x4800u;
        if (got != exp[i]) {
          if (bad < 3)
            fprintf(stderr, "  IQ2_S 2-bit mismatch idx=%d hf=%d i=%d: got=0x%04x exp=0x%04x\n", idx, hf, i, got, exp[i]);
          bad++;
        }
      }
    }
  }
  fails += (bad != 0);
  printf("  %-8s %-24s n=%-5d %s\n", "IQ2_S", "2-bit-grid-pack", 8192, fails ? "MISMATCH" : "0-ULP exact");
  return fails;
}

template <int NG>
static void qdeqq_iq2s_cpu(const uint8_t* row, uint32_t k0, uint32_t q, const uint8_t g2s_p[2048], float out[NG][4]) {
  const uint8_t* b = row + (size_t)(k0 >> 8) * 82;
  const float d = ldh(b);
  const uint32_t ib0 = (k0 >> 5) & 7u;
  const uint32_t qh16 = ld16(b + 66 + (ib0 & ~1u));
  const uint32_t sc16 = ld16(b + 74 + (ib0 & ~1u));
  for (int g2 = 0; g2 < NG; g2 += 2) {
    const uint32_t ib = ib0 + (uint32_t)(g2 >> 1);
    const uint32_t sh8 = 8u * (ib & 1u);
    const uint32_t sc = (sc16 >> sh8) & 0xFFu;
    const uint32_t qh = (qh16 >> sh8) & 0xFFu;
    const float db0 = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
    const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    const uint32_t qs4 = ld32(b + 2 + 4 * ib);
    const uint32_t sg4 = ld32(b + 34 + 4 * ib);
    for (int h = 0; h < 2 && g2 + h < NG; h++) {
      const uint32_t gq = 2u * (uint32_t)h + (q >> 1);
      const uint32_t idx = ((qs4 >> (8 * gq)) & 0xFFu) | (((qh >> (2 * gq)) & 3u) << 8);
      const uint16_t sb = (uint16_t)((sg4 >> (8 * gq + 4 * (q & 1))) & 15u);
      float hv[4];
      unpack_iq2s_2bit_quad(g2s_p[2 * idx + (q & 1)], sb, hv);
      const float db = (h == 0) ? db0 : db1;
      for (int c = 0; c < 4; c++) out[g2 + h][c] = db * hv[c];
    }
  }
}

template <int NG>
static void qdeqq_iq3xxs_cpu(const uint8_t* row, uint32_t k0, uint32_t q, const uint32_t g3xxs[512], float out[NG][4]) {
  const uint8_t* b = row + (size_t)(k0 >> 8) * 98;
  const float d = ldh(b);
  const uint32_t ib0 = (k0 >> 5) & 7u;
  for (int g2 = 0; g2 < NG; g2 += 2) {
    const uint32_t ib = ib0 + (uint32_t)(g2 >> 1);
    const uint32_t aux = ld32(b + 66 + 4 * ib);
    const uint32_t qs0 = ld32(b + 2 + 8 * ib);
    const uint32_t qs1 = ld32(b + 6 + 8 * ib);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    for (int h = 0; h < 2 && g2 + h < NG; h++) {
      const uint32_t gq = 2u * (uint32_t)h + (q >> 1);
      const uint32_t gidx = ((h == 0 ? qs0 : qs1) >> (8 * q)) & 0xFFu;
      const uint32_t s7 = (aux >> (7 * gq)) & 127u;
      const uint16_t sb = (uint16_t)(((s7 | ((popcount32(s7) & 1u) << 7)) >> (4 * (q & 1))) & 15u);
      const uint32_t w0 = g3xxs[2 * gidx], w1 = g3xxs[2 * gidx + 1];
      const uint16_t hw[4] = {(uint16_t)(w0 & 0xFFFFu), (uint16_t)(w0 >> 16),
                              (uint16_t)(w1 & 0xFFFFu), (uint16_t)(w1 >> 16)};
      for (int c = 0; c < 4; c++) {
        const uint16_t sbit = (uint16_t)((sb << (15 - c)) & 0x8000u);
        out[g2 + h][c] = db * f16_to_f32((uint16_t)(hw[c] ^ sbit));
      }
    }
  }
}

template <int NG>
static void qdeqq_iq3s_cpu(const uint8_t* row, uint32_t k0, uint32_t q, const uint32_t g3s[1024], float out[NG][4]) {
  const uint8_t* b = row + (size_t)(k0 >> 8) * 110;
  const float d = ldh(b);
  const uint32_t ib0 = (k0 >> 5) & 7u;
  const uint32_t qh16 = ld16(b + 66 + (ib0 & ~1u));
  const uint32_t sc_byte = b[106 + (ib0 >> 1)];
  for (int g2 = 0; g2 < NG; g2 += 2) {
    const uint32_t ib = ib0 + (uint32_t)(g2 >> 1);
    const uint32_t sc4 = (sc_byte >> (4u * (ib & 1u))) & 0xFu;
    const float db = d * (float)(1u + 2u * sc4) * 0.25f;
    const uint32_t qh = (qh16 >> (8u * (ib & 1u))) & 0xFFu;
    const uint32_t qs0 = ld32(b + 2 + 8 * ib);
    const uint32_t qs1 = ld32(b + 6 + 8 * ib);
    const uint32_t sg4 = ld32(b + 74 + 4 * ib);
    for (int h = 0; h < 2 && g2 + h < NG; h++) {
      const uint32_t q4 = 4u * (uint32_t)h + q;
      const uint32_t idx = (((h == 0 ? qs0 : qs1) >> (8 * q)) & 0xFFu) | (((qh >> q4) & 1u) << 8);
      const uint16_t sb = (uint16_t)((sg4 >> (4u * q4)) & 15u);
      const uint32_t w0 = g3s[2 * idx], w1 = g3s[2 * idx + 1];
      const uint16_t hw[4] = {(uint16_t)(w0 & 0xFFFFu), (uint16_t)(w0 >> 16),
                              (uint16_t)(w1 & 0xFFFFu), (uint16_t)(w1 >> 16)};
      for (int c = 0; c < 4; c++) {
        const uint16_t sbit = (uint16_t)((sb << (15 - c)) & 0x8000u);
        out[g2 + h][c] = db * f16_to_f32((uint16_t)(hw[c] ^ sbit));
      }
    }
  }
}

template <int NG>
static void qdeqq_q1_0_cpu(const uint8_t* row, uint32_t k0, uint32_t q, float out[NG][4]) {
  const uint8_t* b = row + (size_t)(k0 >> 7) * 18;
  const uint16_t dh = ld16(b);
  const uint32_t bo = (k0 & 127u) >> 3;
  const uint32_t qs0 = ld32(b + 2 + bo);
  const uint32_t qs1 = (NG == 4) ? ld32(b + 6 + bo) : 0u;
  for (int g = 0; g < NG; g++) {
    const uint32_t word = (g < 2) ? qs0 : qs1;
    const uint16_t nq = (uint16_t)(~(word >> (16u * (uint32_t)(g & 1) + 4u * q)));
    for (int c = 0; c < 4; c++) {
      const uint16_t sbit = (uint16_t)((nq << (15 - c)) & 0x8000u);
      out[g][c] = f16_to_f32((uint16_t)(dh ^ sbit));
    }
  }
}

template <int NG>
static void qdeqq_mxfp4_cpu(const uint8_t* row, uint32_t k0, uint32_t q, float out[NG][4]) {
  auto e8m0_half = [](uint8_t x) -> float {
    const uint32_t bits = x < 2u ? (0x00200000u << (uint32_t)x) : (((uint32_t)x - 1u) << 23);
    return bitsf(bits);
  };
  auto fp4_val = [](uint32_t nib) -> float {
    const int v = (int)((0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu);
    return (float)((nib & 8u) ? -v : v);
  };
  for (int g2 = 0; g2 < NG; g2 += 2) {
    const uint8_t* b = row + (size_t)((k0 + 16u * (uint32_t)g2) >> 5) * 17;
    const float d = e8m0_half(b[0]);
    const uint8_t* p = b + 1 + 4 * q;
    for (int c = 0; c < 4; c++) {
      out[g2][c] = fp4_val(p[c] & 15u) * d;
      if (g2 + 1 < NG) out[g2 + 1][c] = fp4_val(p[c] >> 4) * d;
    }
  }
}

template <int NG>
static void qdeqq_q4k_cpu(const uint8_t* row, uint32_t k0, uint32_t q, float out[NG][4]) {
  const uint8_t* b = row + (size_t)(k0 >> 8) * 144;
  const uint32_t c = (k0 & 255u) >> 6;
  const uint32_t ql0 = ld32(b + 16 + 32 * c + 4 * q);
  const uint32_t ql1 = ld32(b + 32 + 32 * c + 4 * q);
  if (NG == 4) {
    const float d = ldh(b), dm = ldh(b + 2);
    const uint32_t w0 = ld32(b + 4), w1 = ld32(b + 8);
    float s0, m0, s1, m1;
    if (c < 2) {
      const uint32_t sh = 16u * c;
      s0 = d  * (float)((w0 >> sh) & 63u);
      s1 = d  * (float)((w0 >> (sh + 8u)) & 63u);
      m0 = dm * (float)((w1 >> sh) & 63u);
      m1 = dm * (float)((w1 >> (sh + 8u)) & 63u);
    } else {
      const uint32_t w2 = ld32(b + 12);
      const uint32_t sh = 16u * (c - 2u);
      const uint32_t a0 = (w2 >> sh) & 0xFFu, a1 = (w2 >> (sh + 8u)) & 0xFFu;
      s0 = d  * (float)((a0 & 0xFu) | (((w0 >> (sh + 6u)) & 3u) << 4));
      s1 = d  * (float)((a1 & 0xFu) | (((w0 >> (sh + 14u)) & 3u) << 4));
      m0 = dm * (float)((a0 >> 4)   | (((w1 >> (sh + 6u)) & 3u) << 4));
      m1 = dm * (float)((a1 >> 4)   | (((w1 >> (sh + 14u)) & 3u) << 4));
    }
    for (int i = 0; i < 4; i++) {
      out[0][i] = s0 * (float)((ql0 >> (8 * i)) & 15u) - m0;
      out[1][i] = s0 * (float)((ql1 >> (8 * i)) & 15u) - m0;
      out[2][i] = s1 * (float)((ql0 >> (8 * i + 4)) & 15u) - m1;
      out[3][i] = s1 * (float)((ql1 >> (8 * i + 4)) & 15u) - m1;
    }
  } else {
    const uint32_t hf = (k0 >> 5) & 1u;
    const int j = (int)(2 * c + hf);
    const uint8_t* sc = b + 4;
    float s, m;
    if (j < 4) { s = (float)(sc[j] & 63); m = (float)(sc[j + 4] & 63); }
    else { s = (float)((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)); m = (float)((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)); }
    const float ds = ldh(b) * s, dm = ldh(b + 2) * m;
    for (int i = 0; i < 4; i++) {
      out[0][i] = ds * (float)(((ql0 >> (4 * hf)) >> (8 * i)) & 15u) - dm;
      out[1][i] = ds * (float)(((ql1 >> (4 * hf)) >> (8 * i)) & 15u) - dm;
    }
  }
}

template <int NG>
static void qdeqq_q3k_cpu(const uint8_t* row, uint32_t k0, uint32_t q, float out[NG][4]) {
  const uint8_t* b = row + (size_t)(k0 >> 8) * 110;
  const float d = ldh(b + 108);
  const uint32_t sub0 = (k0 & 255u) >> 4;
  const uint32_t lo_w = (NG == 4) ? ld32(b + 96 + (sub0 & 7u)) : (uint32_t)ld16(b + 96 + (sub0 & 7u));
  const uint32_t hi_w = (NG == 4) ? ld32(b + 104) : (uint32_t)ld16(b + 104 + (sub0 & 3u));
  const uint8_t* qp0 = b + 32 + 32 * (sub0 >> 3) + 4 * q;
  const uint32_t ql0 = ld32(qp0), ql1 = ld32(qp0 + 16);
  const uint32_t hm0 = ld32(b + 4 * q), hm1 = ld32(b + 16 + 4 * q);
  for (int g = 0; g < NG; g++) {
    const uint32_t sub = sub0 + (uint32_t)g;
    const uint32_t lo_b = (lo_w >> (8 * g)) & 0xFFu;
    const uint32_t lo4 = (sub & 8u) ? (lo_b >> 4) : (lo_b & 0xFu);
    const uint32_t hi2 = (((hi_w >> (8 * g)) & 0xFFu) >> (2u * (sub >> 2))) & 3u;
    const float dl = d * (float)((int)(lo4 | (hi2 << 4)) - 32);
    const uint32_t ql = (((g & 1) ? ql1 : ql0) >> (sub & 6u)) & 0x03030303u;
    const uint32_t hm = ((((g & 1) ? hm1 : hm0) >> (sub >> 1)) & 0x01010101u) << 2;
    const uint32_t comb = ql | hm;
    for (int i = 0; i < 4; i++) out[g][i] = dl * ((float)((comb >> (8 * i)) & 0xFFu) - 4.f);
  }
}

template <int NG>
static void qdeqq_q2k_cpu(const uint8_t* row, uint32_t k0, uint32_t q, float out[NG][4]) {
  const uint8_t* b = row + (size_t)(k0 >> 8) * 84;
  const float d = ldh(b + 80), dm = ldh(b + 82);
  const uint32_t sub0 = (k0 & 255u) >> 4;
  const uint32_t sc_w = (NG == 4) ? ld32(b + sub0) : (uint32_t)ld16(b + sub0);
  const uint8_t* qp0 = b + 16 + 32 * (sub0 >> 3) + 4 * q;
  const uint32_t ql0 = ld32(qp0), ql1 = ld32(qp0 + 16);
  for (int g = 0; g < NG; g++) {
    const uint32_t sub = sub0 + (uint32_t)g;
    const uint32_t sb = (sc_w >> (8 * g)) & 0xFFu;
    const float dl = d * (float)(sb & 0xFu), ml = dm * (float)(sb >> 4);
    const uint32_t ql = (((g & 1) ? ql1 : ql0) >> (sub & 6u)) & 0x03030303u;
    for (int i = 0; i < 4; i++) out[g][i] = dl * (float)((ql >> (8 * i)) & 0xFFu) - ml;
  }
}

template <int NG, typename Fn>
static int check_qdeqq_type(QType t, const std::vector<uint8_t>& blocks, int64_t n, const char* label, Fn fn) {
  std::vector<float> exp((size_t)n), got((size_t)n, 0.f);
  ref::dequant_row(t, blocks.data(), exp.data(), n);
  constexpr uint32_t TK = 16u * NG;
  for (uint32_t k0 = 0; k0 < (uint32_t)n; k0 += TK) {
    for (uint32_t q = 0; q < 4; q++) {
      float v[NG][4];
      fn(blocks.data(), k0, q, v);
      for (int g = 0; g < NG; g++)
        for (int c = 0; c < 4; c++) got[k0 + 16u * (uint32_t)g + 4u * q + (uint32_t)c] = v[g][c];
    }
  }
  return check_exact(t, got.data(), exp.data(), n, label);
}

static int test_qdeqq_hoisted_bit_exact() {
  static const uint32_t g2s[4096] = {Q_IQ2S_GRID_HALF_VALUES};
  static const uint32_t g3xxs[512] = {Q_IQ3XXS_GRID_HALF_VALUES};
  static const uint32_t g3s[1024] = {Q_IQ3S_GRID_HALF_VALUES};
  uint8_t g2s_p[2048];
  pack_iq2s_2bit(g2s, g2s_p);

  int fails = 0;
  printf("hoisted QDeqq 0-ULP bit-exact (NG=2/TK=32 & NG=4/TK=64 vs ref::dequant_row):\n");

  auto run_both = [&](QType t, int64_t n_blocks, uint64_t seed, auto fn2, auto fn4) {
    const int64_t n = n_blocks * ms::q::block_elems(t);
    auto blocks = det_blocks(t, n_blocks, seed);
    fails += check_qdeqq_type<2>(t, blocks, n, "QDeqq-NG2-TK32", fn2);
    fails += check_qdeqq_type<4>(t, blocks, n, "QDeqq-NG4-TK64", fn4);
  };

  run_both(QType::IQ2_S, 4, 0xA25001ull,
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[2][4]) { qdeqq_iq2s_cpu<2>(r, k0, q, g2s_p, o); },
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[4][4]) { qdeqq_iq2s_cpu<4>(r, k0, q, g2s_p, o); });
  run_both(QType::IQ3_XXS, 4, 0xA30002ull,
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[2][4]) { qdeqq_iq3xxs_cpu<2>(r, k0, q, g3xxs, o); },
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[4][4]) { qdeqq_iq3xxs_cpu<4>(r, k0, q, g3xxs, o); });
  run_both(QType::IQ3_S, 4, 0xA35003ull,
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[2][4]) { qdeqq_iq3s_cpu<2>(r, k0, q, g3s, o); },
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[4][4]) { qdeqq_iq3s_cpu<4>(r, k0, q, g3s, o); });
  run_both(QType::Q1_0, 4, 0xA10004ull,
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[2][4]) { qdeqq_q1_0_cpu<2>(r, k0, q, o); },
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[4][4]) { qdeqq_q1_0_cpu<4>(r, k0, q, o); });
  run_both(QType::MXFP4, 8, 0xAF4005ull,
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[2][4]) { qdeqq_mxfp4_cpu<2>(r, k0, q, o); },
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[4][4]) { qdeqq_mxfp4_cpu<4>(r, k0, q, o); });
  run_both(QType::Q4_K, 4, 0xA40006ull,
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[2][4]) { qdeqq_q4k_cpu<2>(r, k0, q, o); },
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[4][4]) { qdeqq_q4k_cpu<4>(r, k0, q, o); });
  run_both(QType::Q3_K, 4, 0xA30007ull,
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[2][4]) { qdeqq_q3k_cpu<2>(r, k0, q, o); },
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[4][4]) { qdeqq_q3k_cpu<4>(r, k0, q, o); });
  run_both(QType::Q2_K, 4, 0xA20008ull,
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[2][4]) { qdeqq_q2k_cpu<2>(r, k0, q, o); },
           [&](const uint8_t* r, uint32_t k0, uint32_t q, float o[4][4]) { qdeqq_q2k_cpu<4>(r, k0, q, o); });

  // MXFP4 e8m0 edge-case scales (0, 1, 2, 127, 128, 129) at both NG=2 and NG=4
  {
    const uint8_t exps[6] = {0, 1, 2, 127, 128, 129};
    std::vector<uint8_t> blks(6 * 17, 0);
    for (int b = 0; b < 6; b++) {
      blks[b * 17] = exps[b];
      for (int j = 0; j < 16; j++) blks[b * 17 + 1 + j] = (uint8_t)(j | ((15 - j) << 4));
    }
    fails += check_qdeqq_type<2>(QType::MXFP4, blks, 6 * 32, "QDeqq-e8m0-NG2",
                                 [](const uint8_t* r, uint32_t k0, uint32_t q, float o[2][4]) { qdeqq_mxfp4_cpu<2>(r, k0, q, o); });
    fails += check_qdeqq_type<4>(QType::MXFP4, blks, 6 * 32, "QDeqq-e8m0-NG4",
                                 [](const uint8_t* r, uint32_t k0, uint32_t q, float o[4][4]) { qdeqq_mxfp4_cpu<4>(r, k0, q, o); });
  }

  return fails;
}

template <int NG>
static void qdeqq_mxfp4_packed4_cpu(const uint8_t* row, uint32_t k0, uint32_t q, float out[NG][4]) {
  auto e8m0_half = [](uint8_t x) -> float {
    const uint32_t bits = x < 2u ? (0x00200000u << (uint32_t)x) : (((uint32_t)x - 1u) << 23);
    return bitsf(bits);
  };
  auto fp4_val = [](uint32_t nib) -> float {
    const int v = (int)((0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu);
    return (float)((nib & 8u) ? -v : v);
  };
  for (int g2 = 0; g2 < NG; g2 += 2) {
    const uint8_t* b = row + (size_t)((k0 + 16u * (uint32_t)g2) >> 5) * 17;
    const float d = e8m0_half(b[0]);
    const uint8_t* p = b + 1 + 4 * q;
    // Mirrors MSL `const uchar4 b = *(device const packed_uchar4*)p;` (1-byte aligned 4-byte load).
    uint8_t packed[4];
    memcpy(packed, p, 4);
    for (int c = 0; c < 4; c++) {
      out[g2][c] = fp4_val(packed[c] & 15u) * d;
      if (g2 + 1 < NG) out[g2 + 1][c] = fp4_val(packed[c] >> 4) * d;
    }
  }
}

static int test_mxfp4_packed4_odd_even_exact() {
  int fails = 0;
  printf("MXFP4 packed_uchar4 0-ULP equivalence at odd and even 17-byte block offsets:\n");

  auto check_with_base_shift = [&](const std::vector<uint8_t>& raw, int64_t n_blocks, const char* tag) {
    const int64_t n = n_blocks * 32;
    std::vector<float> exp((size_t)n);
    ref::dequant_row(QType::MXFP4, raw.data(), exp.data(), n);

    for (size_t shift = 0; shift < 2; shift++) {
      std::vector<uint8_t> buf(raw.size() + 2, 0xCC);
      uint8_t* base = buf.data() + shift;
      for (size_t i = 0; i < raw.size(); i++) base[i] = raw[i];

      bool saw_odd = false, saw_even = false;
      for (int64_t bi = 0; bi < n_blocks; bi++) {
        const uintptr_t addr = (uintptr_t)(base + (size_t)bi * 17 + 1);
        if (addr & 1u) saw_odd = true;
        else saw_even = true;
      }
      if (!saw_odd || !saw_even) {
        fprintf(stderr, "  FAIL MXFP4 %s shift=%zu: expected both odd and even payload addresses\n", tag, shift);
        fails++;
      }

      std::vector<float> got_tk32((size_t)n, 0.f), got_tk64((size_t)n, 0.f);
      for (uint32_t k0 = 0; k0 < (uint32_t)n; k0 += 32) {
        for (uint32_t q = 0; q < 4; q++) {
          float v[2][4];
          qdeqq_mxfp4_packed4_cpu<2>(base, k0, q, v);
          for (int g = 0; g < 2; g++)
            for (int c = 0; c < 4; c++) got_tk32[k0 + 16u * (uint32_t)g + 4u * q + (uint32_t)c] = v[g][c];
        }
      }
      for (uint32_t k0 = 0; k0 < (uint32_t)n; k0 += 64) {
        for (uint32_t q = 0; q < 4; q++) {
          float v[4][4];
          qdeqq_mxfp4_packed4_cpu<4>(base, k0, q, v);
          for (int g = 0; g < 4; g++)
            for (int c = 0; c < 4; c++) got_tk64[k0 + 16u * (uint32_t)g + 4u * q + (uint32_t)c] = v[g][c];
        }
      }
      char lbl32[64], lbl64[64];
      snprintf(lbl32, sizeof(lbl32), "%s-s%zu-TK32", tag, shift);
      snprintf(lbl64, sizeof(lbl64), "%s-s%zu-TK64", tag, shift);
      fails += check_exact(QType::MXFP4, got_tk32.data(), exp.data(), n, lbl32);
      fails += check_exact(QType::MXFP4, got_tk64.data(), exp.data(), n, lbl64);
    }
  };

  check_with_base_shift(det_blocks(QType::MXFP4, 8, 0xAF4017ull), 8, "packed4-det");

  // 6 e8m0 edge-case blocks (padded to 8 blocks for TK=64 coverage)
  {
    const uint8_t exps[8] = {0, 1, 2, 127, 128, 129, 254, 126};
    std::vector<uint8_t> blks(8 * 17, 0);
    for (int b = 0; b < 8; b++) {
      blks[b * 17] = exps[b];
      for (int j = 0; j < 16; j++) blks[b * 17 + 1 + j] = (uint8_t)(j | ((15 - j) << 4));
    }
    check_with_base_shift(blks, 8, "packed4-e8m0");
  }
  return fails;
}

static int test_moe_prefill_dispatch_helpers() {
  int fails = 0;
  auto expect = [&](bool cond, const char* msg) {
    if (!cond) {
      fprintf(stderr, "  FAIL moe_prefill_dispatch: %s\n", msg);
      fails++;
    }
  };

  // MXFP4: TK=64 on both gate/up and down when deqq_opt=true, TK=32 when deqq_opt=false
  const ms::q::MoeRKern exp_gu64[ms::q::kMoeTileCls] = {
      {64, 16, 64, 4}, {48, 16, 64, 4}, {32, 32, 64, 4}, {16, 32, 64, 4}};
  const ms::q::MoeRKern exp_dn64[ms::q::kMoeTileCls] = {
      {64, 32, 64, 4}, {48, 32, 64, 4}, {32, 64, 64, 4}, {16, 64, 64, 4}};
  for (int c = 0; c < ms::q::kMoeTileCls; c++) {
    const auto gu_opt = ms::q::moe_prefill_rk(QType::MXFP4, false, c, true);
    const auto dn_opt = ms::q::moe_prefill_rk(QType::MXFP4, true, c, true);
    expect(gu_opt == exp_gu64[c], "MXFP4 deqq_opt=true gate/up must use TK=64");
    expect(dn_opt == exp_dn64[c], "MXFP4 deqq_opt=true down must use TK=64");

    const auto gu_base = ms::q::moe_prefill_rk(QType::MXFP4, false, c, false);
    const auto dn_base = ms::q::moe_prefill_rk(QType::MXFP4, true, c, false);
    expect(gu_base.tk == 32 && gu_base.tm == exp_gu64[c].tm && gu_base.tn == exp_gu64[c].tn,
           "MXFP4 deqq_opt=false gate/up must use TK=32");
    expect(dn_base.tk == 32 && dn_base.tm == exp_dn64[c].tm && dn_base.tn == exp_dn64[c].tn,
           "MXFP4 deqq_opt=false down must use TK=32");
  }

  // 1-bit types: TK=64 gu always, TK=64 down only when deqq_opt=true (Q_MOER_BASE only compiles TK=32 down)
  for (QType t : {QType::IQ1_S, QType::IQ1_M, QType::Q1_0}) {
    expect(ms::q::moe_prefill_rk(t, false, 0, true).tk == 64, "1-bit gu deqq_opt=true TK=64");
    expect(ms::q::moe_prefill_rk(t, true, 0, true).tk == 64, "1-bit down deqq_opt=true TK=64");
    expect(ms::q::moe_prefill_rk(t, false, 0, false).tk == 64, "1-bit gu deqq_opt=false TK=64");
    expect(ms::q::moe_prefill_rk(t, true, 0, false).tk == 32, "1-bit down deqq_opt=false TK=32");
  }

  // Other routed/shared types stay TK=32
  for (QType t : {QType::Q4_K, QType::Q3_K, QType::Q2_K, QType::IQ2_S, QType::IQ2_XXS, QType::IQ2_XS,
                  QType::IQ3_S, QType::IQ3_XXS, QType::Q6_K, QType::Q8_0}) {
    expect(ms::q::moe_prefill_rk(t, false, 0, true).tk == 32, "other type gu deqq_opt=true TK=32");
    expect(ms::q::moe_prefill_rk(t, true, 0, true).tk == 32, "other type down deqq_opt=true TK=32");
    expect(ms::q::moe_prefill_rk(t, false, 0, false).tk == 32, "other type gu deqq_opt=false TK=32");
    expect(ms::q::moe_prefill_rk(t, true, 0, false).tk == 32, "other type down deqq_opt=false TK=32");
  }

  // _base kernel naming
  expect(ms::q::moe_prefill_rname("q_moe_rgu_", "mxfp4", QType::MXFP4, exp_gu64[0], true) ==
             "q_moe_rgu_mxfp4_64x16k64s4",
         "MXFP4 optimized gu kernel name");
  expect(ms::q::moe_prefill_rname("q_moe_rdown_", "mxfp4", QType::MXFP4, exp_dn64[0], true) ==
             "q_moe_rdown_mxfp4_64x32k64s4",
         "MXFP4 optimized down kernel name");
  expect(ms::q::moe_prefill_rname("q_moe_rgu_", "mxfp4", QType::MXFP4, {64, 16, 32, 4}, false) ==
             "q_moe_rgu_mxfp4_64x16k32s4_base",
         "MXFP4 baseline gu _base kernel name");
  expect(ms::q::moe_prefill_rname("q_moe_rdown_", "mxfp4", QType::MXFP4, {64, 32, 32, 4}, false) ==
             "q_moe_rdown_mxfp4_64x32k32s4_base",
         "MXFP4 baseline down _base kernel name");
  expect(ms::q::moe_prefill_rname("q_moe_rgu_", "iq1_s", QType::IQ1_S, {64, 16, 64, 4}, false) ==
             "q_moe_rgu_iq1_s_64x16k64s4",
         "IQ1_S has no _base suffix even when deqq_opt=false");
  for (QType t : {QType::IQ2_S, QType::IQ3_XXS, QType::IQ3_S, QType::Q1_0,
                  QType::MXFP4, QType::Q4_K, QType::Q3_K, QType::Q2_K}) {
    expect(ms::q::moe_prefill_has_base(t), "expected type to have _base variant");
  }
  for (QType t : {QType::IQ1_S, QType::IQ1_M, QType::IQ2_XXS, QType::IQ2_XS, QType::Q6_K}) {
    expect(!ms::q::moe_prefill_has_base(t), "expected type not to have _base variant");
  }

  // Threadgroup staging bytes (IQ2_S 2048 B when deqq_opt=true, 16 B when false)
  expect(ms::q::moe_prefill_tg_bytes(QType::IQ2_S, true) == 2048, "IQ2_S deqq_opt=true uses 2048 B TG staging");
  expect(ms::q::moe_prefill_tg_bytes(QType::IQ2_S, false) == 16, "IQ2_S deqq_opt=false uses 16 B TG staging");
  expect(ms::q::moe_prefill_tg_bytes(QType::IQ3_XXS, true) == 2048, "IQ3_XXS uses 2048 B TG staging");
  expect(ms::q::moe_prefill_tg_bytes(QType::IQ2_XXS, true) == 4096, "IQ2_XXS uses 4096 B TG staging");
  expect(ms::q::moe_prefill_tg_bytes(QType::IQ3_S, true) == 4096, "IQ3_S uses 4096 B TG staging");
  expect(ms::q::moe_prefill_tg_bytes(QType::IQ2_XS, true) == 8192, "IQ2_XS uses 8192 B TG staging");
  expect(ms::q::moe_prefill_tg_bytes(QType::MXFP4, true) == 16, "MXFP4 uses 16 B TG staging");

  printf("  moe_prefill dispatch helpers: %s\n", fails ? "FAILED" : "OK");
  return fails;
}

// ----------------------------------------------------------------------------------------------------------------
// 8. MXFP4 opt-in LUT, odd-byte-offset packed_uchar4 extraction, quad scale broadcast, and dense auto_cfg
// ----------------------------------------------------------------------------------------------------------------
static int test_mxfp4_opt_exact_and_autocfg() {
  int fails = 0;
  printf("MXFP4 opt-in LUT, packed_uchar4 odd-offset, dot_raw, and auto_cfg:\n");

  // 1) All 16 LUT entries bit-exact against QB_MXFP4::fp4_val (nibble 8 must be +0.0f == 0x00000000, not -0.0f).
  static const float kMxfp4Lut[16] = {
      0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
      0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
  };
  auto fp4_val = [](uint32_t nib) -> float {
    const int v = (int)((0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu);
    return (float)((nib & 8u) ? -v : v);
  };
  auto e8m0_half = [](uint8_t x) -> float {
    const uint32_t bits = x < 2u ? (0x00200000u << (uint32_t)x) : (((uint32_t)x - 1u) << 23);
    return bitsf(bits);
  };
  {
    float got[16], exp[16];
    for (uint32_t nib = 0; nib < 16; nib++) {
      got[nib] = kMxfp4Lut[nib];
      exp[nib] = fp4_val(nib);
    }
    if (fbits(kMxfp4Lut[8]) != 0x00000000u) {
      fprintf(stderr, "  MISMATCH MXFP4 LUT[8]: got 0x%08x, expected +0.0f (0x00000000)\n", fbits(kMxfp4Lut[8]));
      fails++;
    }
    fails += check_exact(QType::MXFP4, got, exp, 16, "lut16-vs-fp4_val");
  }

  // 2) Odd-byte-offset packed_uchar4 extraction + quad_broadcast scale + dot_raw vs baseline dot across 17-byte blocks.
  //    Block b sits at offset 17*b, so b + 1 + 4*sub is at odd addresses for even b and even addresses for odd b.
  {
    const int n_blocks = 8;
    std::vector<uint8_t> blks = det_blocks(QType::MXFP4, n_blocks, 0xF4012345ull);
    // Ensure nibble 8 (0x88, 0x80, 0x08) and e8m0 edge scales (0, 1, 2, 127, 128, 129) appear at odd & even blocks.
    const uint8_t edge_e[6] = {0, 1, 2, 127, 128, 129};
    for (int b = 0; b < 6; b++) {
      blks[(size_t)b * 17] = edge_e[b];
      blks[(size_t)b * 17 + 1] = 0x88;
      blks[(size_t)b * 17 + 2] = 0x80;
      blks[(size_t)b * 17 + 3] = 0x08;
    }

    SplitMix64 rng(0x987654321ull);
    std::vector<float> x((size_t)n_blocks * 32);
    for (float& v : x) v = ((int)(rng.next() & 0xFFFF) - 32768) * 0.0009765625f;

    std::vector<float> got_deq((size_t)n_blocks * 32), exp_deq((size_t)n_blocks * 32);
    ref::dequant_row(QType::MXFP4, blks.data(), exp_deq.data(), (int64_t)n_blocks * 32);

    std::vector<float> got_dot((size_t)n_blocks * 4), exp_dot((size_t)n_blocks * 4);
    for (int b = 0; b < n_blocks; b++) {
      const uint8_t* bp = blks.data() + (size_t)b * 17;
      // Simulate 4 cooperating quad lanes (sub = 0..3): only sub == 0 reads bp[0], then quad_broadcast(e, 0).
      const uint8_t quad_e = bp[0];
      for (int sub = 0; sub < 4; sub++) {
        const uint8_t* p = bp + 1 + 4 * sub;
        // 1-byte-aligned 4-byte packed load (matches *(device const packed_uchar4*)p).
        uint8_t q[4];
        memcpy(q, p, 4);

        float lo_opt[4], hi_opt[4], lo_base[4], hi_base[4];
        for (int i = 0; i < 4; i++) {
          lo_opt[i] = kMxfp4Lut[q[i] & 15u];
          hi_opt[i] = kMxfp4Lut[q[i] >> 4];
          lo_base[i] = fp4_val(p[i] & 15u);
          hi_base[i] = fp4_val(p[i] >> 4);
        }
        const float d_opt = e8m0_half(quad_e);
        const float d_base = e8m0_half(bp[0]);
        for (int i = 0; i < 4; i++) {
          got_deq[(size_t)b * 32 + 4 * sub + i] = lo_opt[i] * d_opt;
          got_deq[(size_t)b * 32 + 16 + 4 * sub + i] = hi_opt[i] * d_opt;
        }

        const float* x0 = x.data() + (size_t)b * 32 + 4 * sub;
        const float* x1 = x.data() + (size_t)b * 32 + 16 + 4 * sub;
        auto dot4 = [](const float a[4], const float c[4]) -> float {
          return a[0] * c[0] + a[1] * c[1] + a[2] * c[2] + a[3] * c[3];
        };
        got_dot[(size_t)b * 4 + sub] = d_opt * (dot4(lo_opt, x0) + dot4(hi_opt, x1));
        exp_dot[(size_t)b * 4 + sub] = d_base * (dot4(lo_base, x0) + dot4(hi_base, x1));
      }
    }
    fails += check_exact(QType::MXFP4, got_deq.data(), exp_deq.data(), (int64_t)n_blocks * 32, "packed4-odd-deq");
    fails += check_exact(QType::MXFP4, got_dot.data(), exp_dot.data(), (int64_t)n_blocks * 4, "dot_raw-vs-dot");
  }

  // 3) Portable auto_cfg shapes for MXFP4 (MACSEEK_MXFP4_OPT=0 vs 1) and MACSEEK_MV_* override preservation.
  {
    auto check_cfg = [&](const char* label, ms::q::MvCfg got, int nr, int rsg, int ks) {
      if (got.nr != nr || got.rsg != rsg || got.ks != ks) {
        fprintf(stderr, "  MISMATCH auto_cfg (%s): got {nr=%d, rsg=%d, ks=%d}, exp {nr=%d, rsg=%d, ks=%d}\n",
                label, got.nr, got.rsg, got.ks, nr, rsg, ks);
        fails++;
      }
    };
    using ms::q::MvCfg;
    using ms::q::detail::apply_matvec_cfg_overrides;
    using ms::q::detail::matvec_auto_cfg;

    // Baseline (mxfp4_opt = false): falls through to generic split-K heuristic (ks = 8, rsg = 1 for cols = 2304 / 5120).
    check_cfg("mxfp4-base-512x5120",  matvec_auto_cfg(QType::MXFP4, 512,  5120, false), 1, 1, 8);
    check_cfg("mxfp4-base-2304x5120", matvec_auto_cfg(QType::MXFP4, 2304, 5120, false), 2, 1, 8);
    check_cfg("mxfp4-base-5120x2304", matvec_auto_cfg(QType::MXFP4, 5120, 2304, false), 2, 1, 8);
    check_cfg("mxfp4-base-8192x5120", matvec_auto_cfg(QType::MXFP4, 8192, 5120, false), 4, 1, 8);

    // Opt-in (mxfp4_opt = true): barrier-free ks = 1, nr = rows >= 1024 ? 4 : 1, rsg = rows >= 8192 ? 2 : 1.
    check_cfg("mxfp4-opt-512x5120",   matvec_auto_cfg(QType::MXFP4, 512,   5120, true), 1, 1, 1);
    check_cfg("mxfp4-opt-1024x5120",  matvec_auto_cfg(QType::MXFP4, 1024,  5120, true), 4, 1, 1);
    check_cfg("mxfp4-opt-2304x5120",  matvec_auto_cfg(QType::MXFP4, 2304,  5120, true), 4, 1, 1);
    check_cfg("mxfp4-opt-5120x2304",  matvec_auto_cfg(QType::MXFP4, 5120,  2304, true), 4, 1, 1);
    check_cfg("mxfp4-opt-8192x5120",  matvec_auto_cfg(QType::MXFP4, 8192,  5120, true), 4, 2, 1);
    check_cfg("mxfp4-opt-16384x5120", matvec_auto_cfg(QType::MXFP4, 16384, 5120, true), 4, 2, 1);

    // Explicit cfg and MACSEEK_MV_* env overrides take precedence over auto_cfg.
    const MvCfg base_opt = matvec_auto_cfg(QType::MXFP4, 5120, 2304, true);
    check_cfg("mxfp4-opt-explicit", apply_matvec_cfg_overrides(base_opt, MvCfg{2, 4, 2}, MvCfg{}), 2, 4, 2);
    check_cfg("mxfp4-opt-env-ov",   apply_matvec_cfg_overrides(base_opt, MvCfg{2, 4, 2}, MvCfg{1, 0, 8}), 1, 4, 8);
    check_cfg("mxfp4-opt-env-ks",   apply_matvec_cfg_overrides(base_opt, MvCfg{}, MvCfg{0, 2, 4}), 4, 2, 4);

    // Non-MXFP4 quant types are completely unaffected by mxfp4_opt.
    for (QType qt : {QType::Q1_0, QType::Q8_0, QType::Q4_K, QType::IQ1_S, QType::IQ2_S}) {
      const MvCfg c0 = matvec_auto_cfg(qt, 5120, 2304, false);
      const MvCfg c1 = matvec_auto_cfg(qt, 5120, 2304, true);
      check_cfg(ms::q::type_name(qt), c1, c0.nr, c0.rsg, c0.ks);
    }
    printf("  %-8s %-24s %s\n", "MXFP4", "auto_cfg+overrides", fails ? "MISMATCH" : "OK");
  }

  return fails;
}

}  // namespace

int main() {
  int fails = 0;
  fails += test_analytical_vectors();
  fails += test_golden_digests();
  fails += test_matvec_ref();
  fails += test_q1_0_and_iq2_alu_lut_exact();
  fails += test_kquant_dot_b_exact();
  fails += test_iq2s_2bit_grid_pack();
  fails += test_qdeqq_hoisted_bit_exact();
  fails += test_mxfp4_packed4_odd_even_exact();
  fails += test_moe_prefill_dispatch_helpers();
  fails += test_mxfp4_opt_exact_and_autocfg();
  printf("test_quant_ref: %s\n", fails ? "FAILED" : "all 19 types + QDeqq + MXFP4 opt + dispatch 0-ULP bit-exact OK");
  return fails ? 1 : 0;
}
