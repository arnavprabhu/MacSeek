// CPU reference dequantization. Written from the public block-format descriptions; expression order mirrors the
// format definitions so results are bit-exact with libggml (verified in tests/test_quant_ref.mm).
#include "ref/dequant.hpp"
#include <bit>
#include <cmath>
#include <cstring>
#include <random>
#include "kernels/quant_grids.h"

namespace ref {

static const uint64_t kIQ1S[2048] = {Q_IQ1S_GRID_VALUES};
static const uint64_t kIQ2XXS[256] = {Q_IQ2XXS_GRID_VALUES};
static const uint64_t kIQ2XS[512] = {Q_IQ2XS_GRID_VALUES};
static const uint64_t kIQ2S[1024] = {Q_IQ2S_GRID_VALUES};
static const uint32_t kIQ3XXS[256] = {Q_IQ3XXS_GRID_VALUES};
static const uint32_t kIQ3S[512] = {Q_IQ3S_GRID_VALUES};
static const uint8_t kSigns[128] = {Q_KSIGNS_IQ2XS_VALUES};
static const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static const int8_t kFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

float fp16_to_f32(uint16_t h) { return static_cast<float>(std::bit_cast<_Float16>(h)); }
uint16_t f32_to_fp16(float f) { return std::bit_cast<uint16_t>(static_cast<_Float16>(f)); }
float bf16_to_f32(uint16_t h) { return std::bit_cast<float>((uint32_t)h << 16); }

static inline uint16_t rd16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }

static float e8m0_half(uint8_t x) {  // 2^(x-128) (MXFP4 scale, already halved to match the doubled e2m1 table)
  uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
  return std::bit_cast<float>(bits);
}

static void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
  else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

void dequant_row(QType t, const void* srcv, float* y, int64_t n) {
  const uint8_t* s = (const uint8_t*)srcv;
  switch (t) {
    case QType::F32: memcpy(y, s, n * 4); return;
    case QType::F16: for (int64_t i = 0; i < n; i++) y[i] = fp16_to_f32(rd16(s + 2 * i)); return;
    case QType::BF16: for (int64_t i = 0; i < n; i++) y[i] = bf16_to_f32(rd16(s + 2 * i)); return;
    case QType::Q4_0:
      for (int64_t b = 0; b < n / 32; b++, s += 18, y += 32) {
        const float d = fp16_to_f32(rd16(s));
        for (int j = 0; j < 16; j++) {
          y[j] = ((int)(s[2 + j] & 0xF) - 8) * d;
          y[j + 16] = ((int)(s[2 + j] >> 4) - 8) * d;
        }
      }
      return;
    case QType::Q8_0:
      for (int64_t b = 0; b < n / 32; b++, s += 34) {
        const float d = fp16_to_f32(rd16(s));
        for (int j = 0; j < 32; j++) *y++ = (int8_t)s[2 + j] * d;
      }
      return;
    case QType::Q2_K:
      for (int64_t b = 0; b < n / 256; b++, s += 84) {
        const uint8_t* sc = s;
        const uint8_t* q = s + 16;
        const float d = fp16_to_f32(rd16(s + 80)), mn = fp16_to_f32(rd16(s + 82));
        int is = 0;
        for (int n0 = 0; n0 < 256; n0 += 128, q += 32) {
          int shift = 0;
          for (int j = 0; j < 4; j++, shift += 2) {
            uint8_t sb = sc[is++];
            float dl = d * (sb & 0xF), ml = mn * (sb >> 4);
            for (int l = 0; l < 16; l++) *y++ = dl * (int8_t)((q[l] >> shift) & 3) - ml;
            sb = sc[is++];
            dl = d * (sb & 0xF); ml = mn * (sb >> 4);
            for (int l = 0; l < 16; l++) *y++ = dl * (int8_t)((q[l + 16] >> shift) & 3) - ml;
          }
        }
      }
      return;
    case QType::Q3_K:
      for (int64_t b = 0; b < n / 256; b++, s += 110) {
        const uint8_t* hm = s;
        const uint8_t* q = s + 32;
        const float d_all = fp16_to_f32(rd16(s + 108));
        uint32_t aux[4];
        const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
        uint32_t a0 = rd32(s + 96), a1 = rd32(s + 100), tmp = rd32(s + 104);
        aux[0] = (a0 & km2) | (((tmp >> 0) & km1) << 4);
        aux[1] = (a1 & km2) | (((tmp >> 2) & km1) << 4);
        aux[2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
        aux[3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
        const int8_t* sc = (const int8_t*)aux;
        uint8_t m = 1;
        int is = 0;
        for (int n0 = 0; n0 < 256; n0 += 128, q += 32) {
          int shift = 0;
          for (int j = 0; j < 4; j++, shift += 2, m <<= 1) {
            float dl = d_all * (sc[is++] - 32);
            for (int l = 0; l < 16; l++) *y++ = dl * ((int8_t)((q[l] >> shift) & 3) - (hm[l] & m ? 0 : 4));
            dl = d_all * (sc[is++] - 32);
            for (int l = 0; l < 16; l++) *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - (hm[l + 16] & m ? 0 : 4));
          }
        }
      }
      return;
    case QType::Q4_K:
      for (int64_t b = 0; b < n / 256; b++, s += 144) {
        const float d = fp16_to_f32(rd16(s)), mn = fp16_to_f32(rd16(s + 2));
        const uint8_t *sc = s + 4, *ql = s + 16;
        for (int j = 0, is = 0; j < 256; j += 64, is += 2, ql += 32) {
          uint8_t a, m;
          scale_min_k4(is, sc, a, m); const float d1 = d * a, m1 = mn * m;
          scale_min_k4(is + 1, sc, a, m); const float d2 = d * a, m2 = mn * m;
          for (int l = 0; l < 32; l++) *y++ = d1 * (ql[l] & 0xF) - m1;
          for (int l = 0; l < 32; l++) *y++ = d2 * (ql[l] >> 4) - m2;
        }
      }
      return;
    case QType::Q5_K:
      for (int64_t b = 0; b < n / 256; b++, s += 176) {
        const float d = fp16_to_f32(rd16(s)), mn = fp16_to_f32(rd16(s + 2));
        const uint8_t *sc = s + 4, *qh = s + 16, *ql = s + 48;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0, is = 0; j < 256; j += 64, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
          uint8_t a, m;
          scale_min_k4(is, sc, a, m); const float d1 = d * a, m1 = mn * m;
          scale_min_k4(is + 1, sc, a, m); const float d2 = d * a, m2 = mn * m;
          for (int l = 0; l < 32; l++) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
          for (int l = 0; l < 32; l++) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        }
      }
      return;
    case QType::Q6_K:
      for (int64_t b = 0; b < n / 256; b++, s += 210) {
        const float d = fp16_to_f32(rd16(s + 208));
        const uint8_t *ql = s, *qh = s + 128;
        const int8_t* sc = (const int8_t*)(s + 192);
        for (int h = 0; h < 2; h++, y += 128, ql += 64, qh += 32, sc += 8)
          for (int l = 0; l < 32; l++) {
            int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * sc[is] * q1; y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
          }
      }
      return;
    case QType::IQ1_S:
      for (int64_t b = 0; b < n / 256; b++, s += 50) {
        const float d = fp16_to_f32(rd16(s));
        const uint8_t* qs = s + 2;
        for (int ib = 0; ib < 8; ib++, qs += 4) {
          const uint16_t qh = rd16(s + 34 + 2 * ib);
          const float dl = d * (2 * ((qh >> 12) & 7) + 1);
          const float delta = qh & 0x8000 ? -0.125f : 0.125f;
          for (int l = 0; l < 4; l++, y += 8) {
            const int8_t* g = (const int8_t*)&kIQ1S[qs[l] | (((qh >> 3 * l) & 7) << 8)];
            for (int j = 0; j < 8; j++) y[j] = dl * (g[j] + delta);
          }
        }
      }
      return;
    case QType::IQ1_M:
      for (int64_t b = 0; b < n / 256; b++, s += 56) {
        const uint8_t* qs = s;
        const uint8_t* qh = s + 32;
        const uint16_t sc0 = rd16(s + 48), sc1 = rd16(s + 50), sc2 = rd16(s + 52), sc3 = rd16(s + 54);
        const uint16_t sc[4] = {sc0, sc1, sc2, sc3};
        const uint16_t du = (uint16_t)(((sc0 & 0xF000) >> 12) | ((sc1 & 0xF000) >> 8) | ((sc2 & 0xF000) >> 4) | (sc3 & 0xF000));
        const float d = fp16_to_f32(du);
        for (int ib = 0; ib < 8; ib++, qs += 4, qh += 2) {
          const uint16_t sw = sc[ib >> 1];
          const int sh = 6 * (ib & 1);
          const float dl1 = d * (2 * ((sw >> sh) & 7) + 1);
          const float dl2 = d * (2 * ((sw >> (sh + 3)) & 7) + 1);
          for (int l = 0; l < 4; l++, y += 8) {
            const uint8_t nib = (qh[l >> 1] >> (4 * (l & 1))) & 0xF;
            const int8_t* g = (const int8_t*)&kIQ1S[qs[l] | ((nib & 7) << 8)];
            const float delta = (nib & 8) ? -0.125f : 0.125f;
            const float dl = l < 2 ? dl1 : dl2;
            for (int j = 0; j < 8; j++) y[j] = dl * (g[j] + delta);
          }
        }
      }
      return;
    case QType::IQ2_XS:
      for (int64_t b = 0; b < n / 256; b++, s += 74) {
        const float d = fp16_to_f32(rd16(s));
        const uint8_t* qs = s + 2;
        const uint8_t* scales = s + 66;
        for (int ib = 0; ib < 8; ib++) {
          const float db0 = d * (0.5f + (scales[ib] & 0xF)) * 0.25f;
          const float db1 = d * (0.5f + (scales[ib] >> 4)) * 0.25f;
          for (int l = 0; l < 4; l++, y += 8) {
            const uint16_t w = rd16(qs + 8 * ib + 2 * l);
            const uint8_t* g = (const uint8_t*)&kIQ2XS[w & 511];
            const uint8_t sg = kSigns[w >> 9];
            const float db = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; j++) y[j] = db * g[j] * (sg & (1 << j) ? -1.f : 1.f);
          }
        }
      }
      return;
    case QType::IQ2_S:
      for (int64_t b = 0; b < n / 256; b++, s += 82) {
        const float d = fp16_to_f32(rd16(s));
        const uint8_t* qs = s + 2;
        const uint8_t* signs = s + 34;
        const uint8_t* qh = s + 66;
        const uint8_t* scales = s + 74;
        for (int ib = 0; ib < 8; ib++) {
          const float db0 = d * (0.5f + (scales[ib] & 0xF)) * 0.25f;
          const float db1 = d * (0.5f + (scales[ib] >> 4)) * 0.25f;
          for (int l = 0; l < 4; l++, y += 8) {
            const uint32_t idx = qs[4 * ib + l] | (((qh[ib] >> (2 * l)) & 3u) << 8);
            const uint8_t* g = (const uint8_t*)&kIQ2S[idx];
            const uint8_t sg = signs[4 * ib + l];
            const float db = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; j++) y[j] = db * g[j] * (sg & (1 << j) ? -1.f : 1.f);
          }
        }
      }
      return;
    case QType::IQ3_XXS:
      for (int64_t b = 0; b < n / 256; b++, s += 98) {
        const float d = fp16_to_f32(rd16(s));
        const uint8_t* qs = s + 2;
        for (int ib = 0; ib < 8; ib++) {
          const uint32_t aux = rd32(s + 66 + 4 * ib);
          const float db = d * (0.5f + (aux >> 28)) * 0.5f;
          for (int l = 0; l < 4; l++, y += 8) {
            const uint8_t sg = kSigns[(aux >> (7 * l)) & 127];
            const uint8_t* g0 = (const uint8_t*)&kIQ3XXS[qs[8 * ib + 2 * l]];
            const uint8_t* g1 = (const uint8_t*)&kIQ3XXS[qs[8 * ib + 2 * l + 1]];
            for (int j = 0; j < 4; j++) y[j] = db * g0[j] * (sg & (1 << j) ? -1.f : 1.f);
            for (int j = 0; j < 4; j++) y[j + 4] = db * g1[j] * (sg & (1 << (j + 4)) ? -1.f : 1.f);
          }
        }
      }
      return;
    case QType::IQ3_S:
      for (int64_t b = 0; b < n / 256; b++, s += 110) {
        const float d = fp16_to_f32(rd16(s));
        const uint8_t* qs = s + 2;
        const uint8_t* qh = s + 66;
        const uint8_t* signs = s + 74;
        const uint8_t* scales = s + 106;
        for (int ib = 0; ib < 8; ib++) {
          const uint8_t sc = (scales[ib >> 1] >> (4 * (ib & 1))) & 0xF;
          const float db = d * (1 + 2 * sc) * 0.25f;
          for (int l = 0; l < 4; l++, y += 8) {
            const uint8_t sg = signs[4 * ib + l];
            const uint32_t i0 = qs[8 * ib + 2 * l] | (((qh[ib] >> (2 * l)) & 1u) << 8);
            const uint32_t i1 = qs[8 * ib + 2 * l + 1] | (((qh[ib] >> (2 * l + 1)) & 1u) << 8);
            const uint8_t* g0 = (const uint8_t*)&kIQ3S[i0];
            const uint8_t* g1 = (const uint8_t*)&kIQ3S[i1];
            for (int j = 0; j < 4; j++) y[j] = db * g0[j] * (sg & (1 << j) ? -1.f : 1.f);
            for (int j = 0; j < 4; j++) y[j + 4] = db * g1[j] * (sg & (1 << (j + 4)) ? -1.f : 1.f);
          }
        }
      }
      return;
    case QType::Q1_0:
      for (int64_t b = 0; b < n / 128; b++, s += 18, y += 128) {
        const float d = fp16_to_f32(rd16(s));
        for (int j = 0; j < 128; j++) y[j] = ((s[2 + (j >> 3)] >> (j & 7)) & 1) ? d : -d;
      }
      return;
    case QType::IQ2_XXS:
      for (int64_t b = 0; b < n / 256; b++, s += 66) {
        const float d = fp16_to_f32(rd16(s));
        for (int ib = 0; ib < 8; ib++) {
          const uint8_t* a8 = s + 2 + 8 * ib;
          const uint32_t a1 = rd32(a8 + 4);
          const float db = d * (0.5f + (a1 >> 28)) * 0.25f;
          for (int l = 0; l < 4; l++, y += 8) {
            const uint8_t* g = (const uint8_t*)&kIQ2XXS[a8[l]];
            const uint8_t sg = kSigns[(a1 >> 7 * l) & 127];
            for (int j = 0; j < 8; j++) y[j] = db * g[j] * (sg & (1 << j) ? -1.f : 1.f);
          }
        }
      }
      return;
    case QType::IQ4_NL:
      for (int64_t b = 0; b < n / 32; b++, s += 18, y += 32) {
        const float d = fp16_to_f32(rd16(s));
        for (int j = 0; j < 16; j++) { y[j] = d * kIQ4NL[s[2 + j] & 0xF]; y[j + 16] = d * kIQ4NL[s[2 + j] >> 4]; }
      }
      return;
    case QType::MXFP4:
      for (int64_t b = 0; b < n / 32; b++, s += 17, y += 32) {
        const float d = e8m0_half(s[0]);
        for (int j = 0; j < 16; j++) { y[j] = kFP4[s[1 + j] & 0xF] * d; y[j + 16] = kFP4[s[1 + j] >> 4] * d; }
      }
      return;
  }
}

void matvec_ref(QType t, const void* W, int rows, int cols, const float* x, float* y) {
  std::vector<float> w(cols);
  const size_t rb = ms::q::row_bytes(t, cols);
  for (int r = 0; r < rows; r++) {
    dequant_row(t, (const uint8_t*)W + rb * r, w.data(), cols);
    double acc = 0;
    for (int c = 0; c < cols; c++) acc += (double)w[c] * x[c];
    y[r] = (float)acc;
  }
}

std::vector<uint8_t> random_blocks(QType t, int64_t n, uint32_t seed, float scale) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> byte(0, 255);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int be = ms::q::block_elems(t);
  const size_t bb = ms::q::block_bytes(t);
  const int64_t nb = n / be;
  std::vector<uint8_t> out(nb * bb);
  for (auto& v : out) v = (uint8_t)byte(rng);
  auto put16 = [&](uint8_t* p, uint16_t v) { memcpy(p, &v, 2); };
  auto h = [&](float f) { return f32_to_fp16(f); };
  for (int64_t b = 0; b < nb; b++) {
    uint8_t* p = out.data() + b * bb;
    float sc = scale * (0.5f + 0.5f * std::fabs(nd(rng)));
    switch (t) {
      case QType::F32: { float f = nd(rng) * scale * 10; memcpy(p, &f, 4); } break;
      case QType::F16: put16(p, h(nd(rng) * scale * 10)); break;
      case QType::BF16: { float f = nd(rng) * scale * 10; put16(p, (uint16_t)(std::bit_cast<uint32_t>(f) >> 16)); } break;
      case QType::Q4_0: case QType::Q8_0: case QType::IQ4_NL: case QType::IQ1_S: case QType::IQ2_XXS: case QType::IQ2_XS:
      case QType::IQ2_S: case QType::IQ3_XXS: case QType::IQ3_S: case QType::Q1_0:
        put16(p, h(t == QType::Q8_0 ? sc / 16 : sc)); break;
      case QType::IQ1_M: {
        uint16_t dh = h(sc);
        for (int k = 0; k < 4; k++) {
          uint16_t sw = (uint16_t)((rd16(p + 48 + 2 * k) & 0x0FFF) | (((dh >> (4 * k)) & 0xF) << 12));
          put16(p + 48 + 2 * k, sw);
        }
      } break;
      case QType::Q2_K: put16(p + 80, h(sc / 8)); put16(p + 82, h(sc / 4)); break;
      case QType::Q3_K: put16(p + 108, h(sc / 16)); break;
      case QType::Q4_K:
      case QType::Q5_K: put16(p, h(sc / 8)); put16(p + 2, h(sc / 4)); break;
      case QType::Q6_K: put16(p + 208, h(sc / 32)); break;
      case QType::MXFP4: p[0] = (uint8_t)(120 + byte(rng) % 8); break;
    }
  }
  return out;
}

}  // namespace ref
