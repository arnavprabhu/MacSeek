// Per-type block decoders for the quant module. Every type exposes the same static interface so the matvec /
// matvec_n / matmul / MoE kernels are written once as templates:
//   QK   elements per (super)block      BB  bytes per block
//   LPB  lanes cooperating on one block EPL elements handled per lane  X4 float4 registers of x per lane
//   load_x(xb, sub, xr)  : load the x slice of lane `sub` (xb = x + block*QK) into xr[X4] (+ precomputed sums)
//   dot(b, sub, xr)      : partial dot of block b (lane sub) with xr
//   deq(b, sub, w)       : dequantized weights of lane sub, w[EPL/4] in the same element order as load_x
//   pos(sub, i)          : element index (0..QK-1) of lane-element i  (element order used by load_x / deq)
#pragma once
#include "quant_common.h"

// Runtime pipeline specialization switch (controlled by MACSEEK_QUANT_ALU_LUT; default 0 = baseline
// constant-memory LUTs, 1 = opt-in branchless ALU for Q1_0 / IQ2_XXS / IQ2_XS).
constant int q_quant_alu_lut [[function_constant(0)]];
static inline bool q_use_alu_lut() {
  if (!is_function_constant_defined(q_quant_alu_lut)) return false;
  return q_quant_alu_lut != 0;
}
// Runtime pipeline specialization switch (controlled by MACSEEK_MXFP4_OPT; default 0 = baseline serial
// scalar loads + fp4_val ALU, 1 = opt-in RawHdr hoisting, packed_uchar4 loads, quad-broadcast scale, and LUT).
constant int q_mxfp4_opt [[function_constant(1)]];
static inline bool q_use_mxfp4_opt() {
  if (!is_function_constant_defined(q_mxfp4_opt)) return false;
  return q_mxfp4_opt != 0;
}
struct QB_MXFP4;
template <typename Q>
static inline bool q_raw_hdr_enabled() {
  if constexpr (is_same<Q, QB_MXFP4>::value) return q_use_mxfp4_opt();
  else return true;
}
static inline uint4 q_iq2_signh_alu(uint s7) {
  const uint s8 = s7 | ((popcount(s7) & 1u) << 7);
  return uint4(((s8 & 1u) << 15) | ((s8 & 2u) << 30),
               ((s8 & 4u) << 13) | ((s8 & 8u) << 28),
               ((s8 & 16u) << 11) | ((s8 & 32u) << 26),
               ((s8 & 64u) << 9) | ((s8 & 128u) << 24));
}
static inline uint4 q_iq2_sign_mask(uint s7) {
  return q_use_alu_lut() ? q_iq2_signh_alu(s7) : q_tbl4(q_iq2_signh, s7);
}
static inline float4 q_sign_xor4(float4 v, uint nq_lo4) {
  return as_type<float4>(as_type<uint4>(v) ^ ((uint4(nq_lo4) << uint4(31, 30, 29, 28)) & uint4(0x80000000u)));
}

// ---------------- dense: F32 / F16 / BF16 (virtual block of 256, lanes read 2 coalesced float4/half4) ----------------
struct QB_F32 {
  static constexpr constant int QK = 256, BB = 1024, LPB = 32, EPL = 8, X4 = 2;
  static constexpr constant bool HAS_RAW_HDR = false;
  static constexpr constant bool EXACT_DOT_B = true;
  static inline ushort pos(ushort sub, ushort i) { return (i >> 2) * 128 + sub * 4 + (i & 3); }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) {
    xr[0] = *(device const float4*)(xb + 4 * sub); xr[1] = *(device const float4*)(xb + 128 + 4 * sub);
  }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
    xr[0] = *(threadgroup const float4*)(xb + 4 * sub); xr[1] = *(threadgroup const float4*)(xb + 128 + 4 * sub);
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    device const float4* p = (device const float4*)b;
    w[0] = p[sub]; w[1] = p[32 + sub];
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    device const float4* p = (device const float4*)b;
    return metal::dot(p[sub], xr[0]) + metal::dot(p[32 + sub], xr[1]);
  }
  struct Block { float4 w0, w1; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    device const float4* p = (device const float4*)b;
    return {p[sub], p[32 + sub]};
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    return acc + (metal::dot(u.w0, xr[0]) + metal::dot(u.w1, xr[1]));
  }
};
struct QB_F16 {
  static constexpr constant int QK = 256, BB = 512, LPB = 32, EPL = 8, X4 = 2;
  static constexpr constant bool HAS_RAW_HDR = false;
  static constexpr constant bool EXACT_DOT_B = true;
  static inline ushort pos(ushort sub, ushort i) { return (i >> 2) * 128 + sub * 4 + (i & 3); }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) { QB_F32::load_x(xb, sub, xr); }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) { QB_F32::load_x_tg(xb, sub, xr); }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    device const half4* p = (device const half4*)b;
    w[0] = float4(p[sub]); w[1] = float4(p[32 + sub]);
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    device const half4* p = (device const half4*)b;
    return metal::dot(float4(p[sub]), xr[0]) + metal::dot(float4(p[32 + sub]), xr[1]);
  }
  struct Block { half4 w0, w1; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    device const half4* p = (device const half4*)b;
    return {p[sub], p[32 + sub]};
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    return acc + (metal::dot(float4(u.w0), xr[0]) + metal::dot(float4(u.w1), xr[1]));
  }
};
struct QB_BF16 {
  static constexpr constant int QK = 256, BB = 512, LPB = 32, EPL = 8, X4 = 2;
  static constexpr constant bool HAS_RAW_HDR = false;
  static constexpr constant bool EXACT_DOT_B = true;
  static inline ushort pos(ushort sub, ushort i) { return (i >> 2) * 128 + sub * 4 + (i & 3); }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) { QB_F32::load_x(xb, sub, xr); }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) { QB_F32::load_x_tg(xb, sub, xr); }
  static inline float4 cvt(ushort4 u) { return as_type<float4>(uint4(u) << 16); }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    device const ushort4* p = (device const ushort4*)b;
    w[0] = cvt(p[sub]); w[1] = cvt(p[32 + sub]);
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    device const ushort4* p = (device const ushort4*)b;
    return metal::dot(cvt(p[sub]), xr[0]) + metal::dot(cvt(p[32 + sub]), xr[1]);
  }
  static inline float4 deq4(device const uchar* b, uint j) { return cvt(*(device const ushort4*)(b + 2 * j)); }
  struct Block { ushort4 w0, w1; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    device const ushort4* p = (device const ushort4*)b;
    return {p[sub], p[32 + sub]};
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    return acc + (metal::dot(cvt(u.w0), xr[0]) + metal::dot(cvt(u.w1), xr[1]));
  }
};

// ---------------- Q4_0: {half d; uchar qs[16]} 18 B (split nibbles: lo=0..15, hi=16..31). 4 lanes/block, 8 el each ----
struct QB_Q4_0 {
  static constexpr constant int QK = 32, BB = 18, LPB = 4, EPL = 8, X4 = 2;
  static constexpr constant bool HAS_RAW_HDR = false;
  static constexpr constant bool EXACT_DOT_B = false;
  static inline ushort pos(ushort sub, ushort i) { return (i & 4) ? (16 + 4 * sub + (i & 3)) : (4 * sub + (i & 3)); }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) {
    xr[0] = *(device const float4*)(xb + 4 * sub); xr[1] = *(device const float4*)(xb + 16 + 4 * sub);
  }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
    xr[0] = *(threadgroup const float4*)(xb + 4 * sub); xr[1] = *(threadgroup const float4*)(xb + 16 + 4 * sub);
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const float d = q_ldh(b);
    const uint q = q_ld32(b + 2 + 4 * sub);
    w[0] = d * float4(int4(int(q & 15u) - 8, int((q >> 8) & 15u) - 8, int((q >> 16) & 15u) - 8, int((q >> 24) & 15u) - 8));
    w[1] = d * float4(int4(int((q >> 4) & 15u) - 8, int((q >> 12) & 15u) - 8, int((q >> 20) & 15u) - 8, int((q >> 28) & 15u) - 8));
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    const uint q = q_ld32(b + 2 + 4 * sub);
    const float4 lo = float4(int4(int(q & 15u) - 8, int((q >> 8) & 15u) - 8, int((q >> 16) & 15u) - 8, int((q >> 24) & 15u) - 8));
    const float4 hi = float4(int4(int((q >> 4) & 15u) - 8, int((q >> 12) & 15u) - 8, int((q >> 20) & 15u) - 8, int((q >> 28) & 15u) - 8));
    return q_ldh(b) * (metal::dot(lo, xr[0]) + metal::dot(hi, xr[1]));
  }
};

// ---------------- MXFP4: {uchar e; uchar qs[16]} 17 B (odd block size -> 1-byte-aligned loads; split nibbles: lo=0..15, hi=16..31)
struct QB_MXFP4 {
  static constexpr constant int QK = 32, BB = 17, LPB = 4, EPL = 8, X4 = 2;
  static constexpr constant bool HAS_RAW_HDR = true;
  static constexpr constant bool EXACT_DOT_B = true;
  static inline ushort pos(ushort sub, ushort i) { return (i & 4) ? (16 + 4 * sub + (i & 3)) : (4 * sub + (i & 3)); }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) {
    xr[0] = *(device const float4*)(xb + 4 * sub); xr[1] = *(device const float4*)(xb + 16 + 4 * sub);
  }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
    xr[0] = *(threadgroup const float4*)(xb + 4 * sub); xr[1] = *(threadgroup const float4*)(xb + 16 + 4 * sub);
  }
  static inline float e8m0_half(uchar x) {
    const uint bits = x < 2u ? (0x00200000u << uint(x)) : ((uint(x) - 1u) << 23);
    return as_type<float>(bits);
  }
  static inline float fp4_val(uint nib) {
    const int v = int((0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu);
    return float((nib & 8u) ? -v : v);
  }
  static inline void fp4_8(device const uchar* p, thread float4& lo, thread float4& hi) {
    if (q_use_mxfp4_opt()) {
      const uchar4 q = uchar4(*(device const packed_uchar4*)p);
      lo = float4(q_mxfp4_lut[q.x & 15u], q_mxfp4_lut[q.y & 15u], q_mxfp4_lut[q.z & 15u], q_mxfp4_lut[q.w & 15u]);
      hi = float4(q_mxfp4_lut[q.x >> 4],  q_mxfp4_lut[q.y >> 4],  q_mxfp4_lut[q.z >> 4],  q_mxfp4_lut[q.w >> 4]);
      return;
    }
    const uint b0 = p[0], b1 = p[1], b2 = p[2], b3 = p[3];
    lo = float4(fp4_val(b0 & 15u), fp4_val(b1 & 15u), fp4_val(b2 & 15u), fp4_val(b3 & 15u));
    hi = float4(fp4_val(b0 >> 4),  fp4_val(b1 >> 4),  fp4_val(b2 >> 4),  fp4_val(b3 >> 4));
  }
  struct RawHdr { uchar e; uchar4 q; };
  static inline RawHdr load_raw(device const uchar* b, ushort sub) {
    const uint e0 = (sub == 0) ? uint(b[0]) : 0u;
    const uchar e = uchar(quad_broadcast(e0, ushort(0)));
    const uchar4 q = uchar4(*(device const packed_uchar4*)(b + 1 + 4 * sub));
    return RawHdr{e, q};
  }
  static inline float dot_raw(RawHdr h, ushort sub, thread const float4* xr) {
    (void)sub;
    float4 lo, hi;
    if (q_use_mxfp4_opt()) {
      lo = float4(q_mxfp4_lut[h.q.x & 15u], q_mxfp4_lut[h.q.y & 15u], q_mxfp4_lut[h.q.z & 15u], q_mxfp4_lut[h.q.w & 15u]);
      hi = float4(q_mxfp4_lut[h.q.x >> 4],  q_mxfp4_lut[h.q.y >> 4],  q_mxfp4_lut[h.q.z >> 4],  q_mxfp4_lut[h.q.w >> 4]);
    } else {
      lo = float4(fp4_val(h.q.x & 15u), fp4_val(h.q.y & 15u), fp4_val(h.q.z & 15u), fp4_val(h.q.w & 15u));
      hi = float4(fp4_val(h.q.x >> 4),  fp4_val(h.q.y >> 4),  fp4_val(h.q.z >> 4),  fp4_val(h.q.w >> 4));
    }
    {
      #pragma clang fp reassociate(off)
      return e8m0_half(h.e) * (metal::dot(lo, xr[0]) + metal::dot(hi, xr[1]));
    }
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const float d = e8m0_half(b[0]);
    float4 lo, hi; fp4_8(b + 1 + 4 * sub, lo, hi);
    w[0] = lo * d; w[1] = hi * d;
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    float4 lo, hi; fp4_8(b + 1 + 4 * sub, lo, hi);
    return e8m0_half(b[0]) * (metal::dot(lo, xr[0]) + metal::dot(hi, xr[1]));
  }
  static inline float4 deq4(device const uchar* b, uint j) {
    const uint sh = (j & 16u) >> 2;
    device const uchar* p = b + 1 + (j & 15u);
    return float4(fp4_val((p[0] >> sh) & 15u), fp4_val((p[1] >> sh) & 15u),
                  fp4_val((p[2] >> sh) & 15u), fp4_val((p[3] >> sh) & 15u)) * e8m0_half(b[0]);
  }
  struct Block { half4 q0, q1; float d; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    float4 lo, hi; fp4_8(b + 1 + 4 * sub, lo, hi);
    return {half4(lo), half4(hi), e8m0_half(b[0])};
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float inner = metal::dot(float4(u.q0), xr[0]) + metal::dot(float4(u.q1), xr[1]);
    return precise::fma(u.d, inner, acc);
  }
};

// ---------------- Q8_0: {half d; int8 qs[32]} 34 B. 4 lanes per block, 8 elements each ----------------
struct QB_Q8_0 {
  static constexpr constant int QK = 32, BB = 34, LPB = 4, EPL = 8, X4 = 2;
  static constexpr constant bool HAS_RAW_HDR = false;
  static constexpr constant bool EXACT_DOT_B = true;
  static inline ushort pos(ushort sub, ushort i) { return sub * 8 + i; }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) {
    xr[0] = *(device const float4*)(xb + 8 * sub); xr[1] = *(device const float4*)(xb + 8 * sub + 4);
  }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
    xr[0] = *(threadgroup const float4*)(xb + 8 * sub); xr[1] = *(threadgroup const float4*)(xb + 8 * sub + 4);
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    float d = q_ldh(b);
    w[0] = d * q_i8x4(q_ld32(b + 2 + 8 * sub)); w[1] = d * q_i8x4(q_ld32(b + 6 + 8 * sub));
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    return q_ldh(b) * (metal::dot(q_i8x4(q_ld32(b + 2 + 8 * sub)), xr[0]) + metal::dot(q_i8x4(q_ld32(b + 6 + 8 * sub)), xr[1]));
  }  // 4 consecutive weights starting at element j (j % 4 == 0) of block b (MoE prefill cooperative-tensor dequant)
  static inline float4 deq4(device const uchar* b, uint j) { return q_ldh(b) * q_i8x4(q_ld32(b + 2 + j)); }
  struct Block { half4 q0, q1; float d; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    return {half4(q_i8x4(q_ld32(b + 2 + 8 * sub))), half4(q_i8x4(q_ld32(b + 6 + 8 * sub))), q_ldh(b)};
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float inner = metal::dot(float4(u.q0), xr[0]) + metal::dot(float4(u.q1), xr[1]);
    return precise::fma(u.d, inner, acc);
  }
};

// ---------------- Q6_K: {ql[128]; qh[64]; int8 sc[16]; half d} 210 B. 16 lanes; lane = (half h, l0 = 4*(sub&7)),
// elements 128h + 32k + l0 + j (k,j in 0..3): the 4 elements that share one ql/qh byte column ----------------
struct QB_Q6K {
  static constexpr constant int QK = 256, BB = 210, LPB = 16, EPL = 16, X4 = 4;
  static constexpr constant bool HAS_RAW_HDR = false;
  static constexpr constant bool EXACT_DOT_B = true;
  static inline ushort pos(ushort sub, ushort i) { return 128 * (sub >> 3) + 32 * (i >> 2) + 4 * (sub & 7) + (i & 3); }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) {
    device const float* p = xb + 128 * (sub >> 3) + 4 * (sub & 7);
    for (int k = 0; k < 4; k++) xr[k] = *(device const float4*)(p + 32 * k);
  }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
    threadgroup const float* p = xb + 128 * (sub >> 3) + 4 * (sub & 7);
    for (int k = 0; k < 4; k++) xr[k] = *(threadgroup const float4*)(p + 32 * k);
  }
  static inline void quants(device const uchar* b, ushort sub, thread float4* q, thread float* s) {
    const int h = sub >> 3, l0 = 4 * (sub & 7);
    const uint lo = q_ld32(b + 64 * h + l0), hi = q_ld32(b + 64 * h + 32 + l0), qh = q_ld32(b + 128 + 32 * h + l0);
    // Load all 8 scale bytes for this half in two aligned 32-bit loads instead of 4 scalar byte loads.
    const uint sc01 = q_ld32(b + 192 + 8 * h);
    const uint sc23 = q_ld32(b + 196 + 8 * h);
    const uint sh = (l0 >> 4) * 8u;
    q[0] = q_u8x4((lo & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4)) - 32.f;
    q[1] = q_u8x4((hi & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2)) - 32.f;
    q[2] = q_u8x4(((lo >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u)) - 32.f;
    q[3] = q_u8x4(((hi >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2)) - 32.f;
    s[0] = float(char((sc01 >> sh) & 0xFFu));
    s[1] = float(char((sc01 >> (sh + 16u)) & 0xFFu));
    s[2] = float(char((sc23 >> sh) & 0xFFu));
    s[3] = float(char((sc23 >> (sh + 16u)) & 0xFFu));
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    float4 q[4]; float s[4]; quants(b, sub, q, s);
    const float d = q_ldh(b + 208);
    for (int k = 0; k < 4; k++) w[k] = (d * s[k]) * q[k];
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    float4 q[4]; float s[4]; quants(b, sub, q, s);
    return q_ldh(b + 208) * (s[0] * metal::dot(q[0], xr[0]) + s[1] * metal::dot(q[1], xr[1]) +
                             s[2] * metal::dot(q[2], xr[2]) + s[3] * metal::dot(q[3], xr[3]));
  }  static inline float4 deq4(device const uchar* b, uint j) {
    const uint h = j >> 7, kk = (j >> 5) & 3, l = j & 31;
    const uint ql = q_ld32(b + 64 * h + 32 * (kk & 1) + l) >> (4 * (kk >> 1));
    const uint qh = q_ld32(b + 128 + 32 * h + l) >> (2 * kk);
    const float sc = float(((device const char*)b)[192 + 8 * h + (l >> 4) + 2 * kk]);
    return (q_ldh(b + 208) * sc) * (q_u8x4((ql & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4)) - 32.f);
  }
  struct Block { half4 q[4]; half4 s; float d; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    float4 qf[4]; float sf[4]; quants(b, sub, qf, sf);
    return {{half4(qf[0]), half4(qf[1]), half4(qf[2]), half4(qf[3])},
            half4(sf[0], sf[1], sf[2], sf[3]), q_ldh(b + 208)};
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float d0 = metal::dot(float4(u.q[0]), xr[0]);
    const float d1 = metal::dot(float4(u.q[1]), xr[1]);
    const float d2 = metal::dot(float4(u.q[2]), xr[2]);
    const float d3 = metal::dot(float4(u.q[3]), xr[3]);
    float p2;
    {
      #pragma clang fp contract(off)
      p2 = float(u.s[2]) * d2;
    }
    {
      #pragma clang fp reassociate(off)
      float inner = p2 + float(u.s[0]) * d0;
      inner = inner + float(u.s[1]) * d1;
      inner = inner + float(u.s[3]) * d3;
      return acc + u.d * inner;
    }
  }
};

// ---------------- Q5_K: {half d, dmin; sc[12]; qh[32]; qs[128]} 176 B (multiple of 4 B -> 4-byte aligned loads).
// 16 lanes; lane = (chunk j = sub>>2, l0 = 8*(sub&3)): elements 64j+l0+i (lo nib) and 64j+32+l0+i (hi nib), i=0..7.
// xr[4].xy precomputes sum(xr[0]+xr[1]) and sum(xr[2]+xr[3]) once per block across all NR rows. ----------------
struct QB_Q5K {
  static constexpr constant int QK = 256, BB = 176, LPB = 16, EPL = 16, X4 = 5;
  static constexpr constant bool HAS_RAW_HDR = false;
  static constexpr constant bool EXACT_DOT_B = true;
  static inline ushort pos(ushort sub, ushort i) { return 64 * (sub >> 2) + 8 * (sub & 3) + (i >> 3) * 32 + (i & 7); }
  static inline void finish_x(thread float4* xr) {
    const float4 one = 1.f;
    xr[4] = float4(metal::dot(xr[0] + xr[1], one), metal::dot(xr[2] + xr[3], one), 0.f, 0.f);
  }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) {
    device const float* p = xb + 64 * (sub >> 2) + 8 * (sub & 3);
    xr[0] = *(device const float4*)(p); xr[1] = *(device const float4*)(p + 4);
    xr[2] = *(device const float4*)(p + 32); xr[3] = *(device const float4*)(p + 36);
    finish_x(xr);
  }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
    threadgroup const float* p = xb + 64 * (sub >> 2) + 8 * (sub & 3);
    xr[0] = *(threadgroup const float4*)(p); xr[1] = *(threadgroup const float4*)(p + 4);
    xr[2] = *(threadgroup const float4*)(p + 32); xr[3] = *(threadgroup const float4*)(p + 36);
    finish_x(xr);
  }
  static inline void scales_pair(device const uchar* b, int j, thread float& s0, thread float& m0,
                                 thread float& s1, thread float& m1) {
    const half2 dd = *(device const half2*)b;
    const float d = float(dd.x), dm = float(dd.y);
    const uint w0 = *(device const uint*)(b + 4);
    const uint w1 = *(device const uint*)(b + 8);
    if (j < 2) {
      const uint sh = uint(16 * j);
      s0 = d  * float((w0 >> sh) & 63u);
      s1 = d  * float((w0 >> (sh + 8u)) & 63u);
      m0 = dm * float((w1 >> sh) & 63u);
      m1 = dm * float((w1 >> (sh + 8u)) & 63u);
    } else {
      const uint w2 = *(device const uint*)(b + 12);
      const uint sh = uint(16 * (j - 2));
      const uint a0 = (w2 >> sh) & 0xFFu, a1 = (w2 >> (sh + 8u)) & 0xFFu;
      s0 = d  * float((a0 & 0xFu) | (((w0 >> (sh + 6u)) & 3u) << 4));
      s1 = d  * float((a1 & 0xFu) | (((w0 >> (sh + 14u)) & 3u) << 4));
      m0 = dm * float((a0 >> 4)   | (((w1 >> (sh + 6u)) & 3u) << 4));
      m1 = dm * float((a1 >> 4)   | (((w1 >> (sh + 14u)) & 3u) << 4));
    }
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const int j = sub >> 2, l0 = 8 * (sub & 3);
    const uint ql0 = *(device const uint*)(b + 48 + 32 * j + l0);
    const uint ql1 = *(device const uint*)(b + 52 + 32 * j + l0);
    const uint qh0 = *(device const uint*)(b + 16 + l0) >> (2 * j);
    const uint qh1 = *(device const uint*)(b + 20 + l0) >> (2 * j);
    float s0, m0, s1, m1;
    scales_pair(b, j, s0, m0, s1, m1);
    w[0] = s0 * q_u8x4((ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x01010101u) << 4)) - m0;
    w[1] = s0 * q_u8x4((ql1 & 0x0F0F0F0Fu) | ((qh1 & 0x01010101u) << 4)) - m0;
    w[2] = s1 * q_u8x4(((ql0 >> 4) & 0x0F0F0F0Fu) | ((qh0 & 0x02020202u) << 3)) - m1;
    w[3] = s1 * q_u8x4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh1 & 0x02020202u) << 3)) - m1;
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    const int j = sub >> 2, l0 = 8 * (sub & 3);
    const uint ql0 = *(device const uint*)(b + 48 + 32 * j + l0);
    const uint ql1 = *(device const uint*)(b + 52 + 32 * j + l0);
    const uint qh0 = *(device const uint*)(b + 16 + l0) >> (2 * j);
    const uint qh1 = *(device const uint*)(b + 20 + l0) >> (2 * j);
    float s0, m0, s1, m1;
    scales_pair(b, j, s0, m0, s1, m1);
    const float d0 = metal::dot(q_u8x4((ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x01010101u) << 4)), xr[0]) +
                     metal::dot(q_u8x4((ql1 & 0x0F0F0F0Fu) | ((qh1 & 0x01010101u) << 4)), xr[1]);
    const float d1 = metal::dot(q_u8x4(((ql0 >> 4) & 0x0F0F0F0Fu) | ((qh0 & 0x02020202u) << 3)), xr[2]) +
                     metal::dot(q_u8x4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh1 & 0x02020202u) << 3)), xr[3]);
    return (s0 * d0 - m0 * xr[4].x) + (s1 * d1 - m1 * xr[4].y);
  }
  static inline float4 deq4(device const uchar* b, uint j) {
    const uint c = j >> 6, hf = (j >> 5) & 1, l = j & 31;
    const uint ql = *(device const uint*)(b + 48 + 32 * c + l) >> (4 * hf);
    const uint qh = *(device const uint*)(b + 16 + l) >> (2 * c + hf);
    float s, m;
    q_scale_min_k4(int(2 * c + hf), b + 4, s, m);
    const half2 dd = *(device const half2*)b;
    return (float(dd.x) * s) * q_u8x4((ql & 0x0F0F0F0Fu) | ((qh & 0x01010101u) << 4)) - (float(dd.y) * m);
  }
  struct Block { half4 q[4]; half4 sm; float d, dm; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    const int j = sub >> 2, l0 = 8 * (sub & 3);
    const uint ql0 = *(device const uint*)(b + 48 + 32 * j + l0);
    const uint ql1 = *(device const uint*)(b + 52 + 32 * j + l0);
    const uint qh0 = *(device const uint*)(b + 16 + l0) >> (2 * j);
    const uint qh1 = *(device const uint*)(b + 20 + l0) >> (2 * j);
    const half2 dd = *(device const half2*)b;
    const uint w0 = *(device const uint*)(b + 4);
    const uint w1 = *(device const uint*)(b + 8);
    half sc0, sc1, mc0, mc1;
    if (j < 2) {
      const uint sh = uint(16 * j);
      sc0 = half((w0 >> sh) & 63u); sc1 = half((w0 >> (sh + 8u)) & 63u);
      mc0 = half((w1 >> sh) & 63u); mc1 = half((w1 >> (sh + 8u)) & 63u);
    } else {
      const uint w2 = *(device const uint*)(b + 12);
      const uint sh = uint(16 * (j - 2));
      const uint a0 = (w2 >> sh) & 0xFFu, a1 = (w2 >> (sh + 8u)) & 0xFFu;
      sc0 = half((a0 & 0xFu) | (((w0 >> (sh + 6u)) & 3u) << 4));
      sc1 = half((a1 & 0xFu) | (((w0 >> (sh + 14u)) & 3u) << 4));
      mc0 = half((a0 >> 4)   | (((w1 >> (sh + 6u)) & 3u) << 4));
      mc1 = half((a1 >> 4)   | (((w1 >> (sh + 14u)) & 3u) << 4));
    }
    Block u;
    u.d = float(dd.x); u.dm = float(dd.y);
    u.sm = half4(sc0, sc1, mc0, mc1);
    u.q[0] = half4(q_u8x4((ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x01010101u) << 4)));
    u.q[1] = half4(q_u8x4((ql1 & 0x0F0F0F0Fu) | ((qh1 & 0x01010101u) << 4)));
    u.q[2] = half4(q_u8x4(((ql0 >> 4) & 0x0F0F0F0Fu) | ((qh0 & 0x02020202u) << 3)));
    u.q[3] = half4(q_u8x4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh1 & 0x02020202u) << 3)));
    return u;
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float d0 = metal::dot(float4(u.q[0]), xr[0]) + metal::dot(float4(u.q[1]), xr[1]);
    const float d1 = metal::dot(float4(u.q[2]), xr[2]) + metal::dot(float4(u.q[3]), xr[3]);
    float p_s1, p_m0;
    {
      #pragma clang fp contract(off)
      p_s1 = float(u.sm[1]) * d1;
      p_m0 = float(u.sm[2]) * xr[4].x;
    }
    {
      #pragma clang fp reassociate(off)
      const float inner_s = p_s1 + float(u.sm[0]) * d0;
      const float inner_m = p_m0 + float(u.sm[3]) * xr[4].y;
      const float a1 = acc + u.d * inner_s;
      return a1 - u.dm * inner_m;
    }
  }
};

// ---------------- Q4_K: {half d, dmin; u8 sc[12]; u8 qs[128]} 144 B. Same 16-lane chunk/nibble layout as QB_Q5K -----
struct QB_Q4K {
  static constexpr constant int QK = 256, BB = 144, LPB = 16, EPL = 16, X4 = 5;
  static constexpr constant bool HAS_RAW_HDR = false;
  static constexpr constant bool EXACT_DOT_B = true;
  static inline ushort pos(ushort sub, ushort i) { return 64 * (sub >> 2) + 8 * (sub & 3) + (i >> 3) * 32 + (i & 7); }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) { QB_Q5K::load_x(xb, sub, xr); }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) { QB_Q5K::load_x_tg(xb, sub, xr); }
  static inline void scales_pair(device const uchar* b, int j, thread float& s0, thread float& m0,
                                 thread float& s1, thread float& m1) {
    const float d = q_ldh(b), dm = q_ldh(b + 2);
    const uint w0 = q_ld32(b + 4), w1 = q_ld32(b + 8);
    if (j < 2) {
      const uint sh = uint(16 * j);
      s0 = d  * float((w0 >> sh) & 63u);
      s1 = d  * float((w0 >> (sh + 8u)) & 63u);
      m0 = dm * float((w1 >> sh) & 63u);
      m1 = dm * float((w1 >> (sh + 8u)) & 63u);
    } else {
      const uint w2 = q_ld32(b + 12);
      const uint sh = uint(16 * (j - 2));
      const uint a0 = (w2 >> sh) & 0xFFu, a1 = (w2 >> (sh + 8u)) & 0xFFu;
      s0 = d  * float((a0 & 0xFu) | (((w0 >> (sh + 6u)) & 3u) << 4));
      s1 = d  * float((a1 & 0xFu) | (((w0 >> (sh + 14u)) & 3u) << 4));
      m0 = dm * float((a0 >> 4)   | (((w1 >> (sh + 6u)) & 3u) << 4));
      m1 = dm * float((a1 >> 4)   | (((w1 >> (sh + 14u)) & 3u) << 4));
    }
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const int j = sub >> 2, l0 = 8 * (sub & 3);
    const uint ql0 = q_ld32(b + 16 + 32 * j + l0);
    const uint ql1 = q_ld32(b + 20 + 32 * j + l0);
    float s0, m0, s1, m1;
    scales_pair(b, j, s0, m0, s1, m1);
    w[0] = s0 * q_u8x4(ql0 & 0x0F0F0F0Fu) - m0;
    w[1] = s0 * q_u8x4(ql1 & 0x0F0F0F0Fu) - m0;
    w[2] = s1 * q_u8x4((ql0 >> 4) & 0x0F0F0F0Fu) - m1;
    w[3] = s1 * q_u8x4((ql1 >> 4) & 0x0F0F0F0Fu) - m1;
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    const int j = sub >> 2, l0 = 8 * (sub & 3);
    const uint ql0 = q_ld32(b + 16 + 32 * j + l0);
    const uint ql1 = q_ld32(b + 20 + 32 * j + l0);
    float s0, m0, s1, m1;
    scales_pair(b, j, s0, m0, s1, m1);
    const float d0 = metal::dot(q_u8x4(ql0 & 0x0F0F0F0Fu), xr[0]) +
                     metal::dot(q_u8x4(ql1 & 0x0F0F0F0Fu), xr[1]);
    const float d1 = metal::dot(q_u8x4((ql0 >> 4) & 0x0F0F0F0Fu), xr[2]) +
                     metal::dot(q_u8x4((ql1 >> 4) & 0x0F0F0F0Fu), xr[3]);
    {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      return (s0 * d0 - m0 * xr[4].x) + (s1 * d1 - m1 * xr[4].y);
    }
  }
  static inline float4 deq4(device const uchar* b, uint j) {
    const uint c = j >> 6, hf = (j >> 5) & 1, l = j & 31;
    const uint ql = q_ld32(b + 16 + 32 * c + l) >> (4 * hf);
    float s, m;
    q_scale_min_k4(int(2 * c + hf), b + 4, s, m);
    return (q_ldh(b) * s) * q_u8x4(ql & 0x0F0F0F0Fu) - (q_ldh(b + 2) * m);
  }
  struct Block { half4 q[4]; float s0, m0, s1, m1; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    const int j = sub >> 2, l0 = 8 * (sub & 3);
    const uint ql0 = q_ld32(b + 16 + 32 * j + l0);
    const uint ql1 = q_ld32(b + 20 + 32 * j + l0);
    float s0, m0, s1, m1;
    scales_pair(b, j, s0, m0, s1, m1);
    return {{half4(q_u8x4(ql0 & 0x0F0F0F0Fu)), half4(q_u8x4(ql1 & 0x0F0F0F0Fu)),
             half4(q_u8x4((ql0 >> 4) & 0x0F0F0F0Fu)), half4(q_u8x4((ql1 >> 4) & 0x0F0F0F0Fu))},
            s0, m0, s1, m1};
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float d0 = metal::dot(float4(u.q[0]), xr[0]) + metal::dot(float4(u.q[1]), xr[1]);
    const float d1 = metal::dot(float4(u.q[2]), xr[2]) + metal::dot(float4(u.q[3]), xr[3]);
    {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      const float term = (u.s0 * d0 - u.m0 * xr[4].x) + (u.s1 * d1 - u.m1 * xr[4].y);
      return acc + term;
    }
  }
};

// ---------------- Q3_K: {u8 hmask[32]; u8 qs[64]; u8 scales[12]; half d} 110 B. 16 lanes -> 16 contiguous el/lane ---
struct QB_Q3K {
  static constexpr constant int QK = 256, BB = 110, LPB = 16, EPL = 16, X4 = 4;
  static constexpr constant bool HAS_RAW_HDR = false;
  static constexpr constant bool EXACT_DOT_B = true;
  static inline ushort pos(ushort sub, ushort i) { return 16 * sub + i; }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) {
    device const float4* p = (device const float4*)(xb + 16 * sub);
    xr[0] = p[0]; xr[1] = p[1]; xr[2] = p[2]; xr[3] = p[3];
  }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
    threadgroup const float4* p = (threadgroup const float4*)(xb + 16 * sub);
    xr[0] = p[0]; xr[1] = p[1]; xr[2] = p[2]; xr[3] = p[3];
  }
  static inline float scale(device const uchar* b, uint sub) {
    const uint lo4 = (sub & 8u) ? (uint(b[96 + (sub & 7u)]) >> 4) : (uint(b[96 + (sub & 7u)]) & 0xFu);
    const uint hi2 = (uint(b[104 + (sub & 3u)]) >> (2u * (sub >> 2))) & 3u;
    return q_ldh(b + 108) * float(int(lo4 | (hi2 << 4)) - 32);
  }
  static inline float4 unpack4(device const uchar* qp, device const uchar* hp, uint qsh, uint hsh) {
    const uint ql = (q_ld32(qp) >> qsh) & 0x03030303u;
    const uint hm = ((q_ld32(hp) >> hsh) & 0x01010101u) << 2;
    return q_u8x4(ql | hm) - 4.f;
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const float dl = scale(b, sub);
    const uint qsh = sub & 6u, hsh = sub >> 1;
    device const uchar* qp = b + 32 + 32 * (sub >> 3) + 16 * (sub & 1);
    device const uchar* hp = b + 16 * (sub & 1);
    for (int k = 0; k < 4; k++) w[k] = dl * unpack4(qp + 4 * k, hp + 4 * k, qsh, hsh);
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    const uint qsh = sub & 6u, hsh = sub >> 1;
    device const uchar* qp = b + 32 + 32 * (sub >> 3) + 16 * (sub & 1);
    device const uchar* hp = b + 16 * (sub & 1);
    const float d0 = metal::dot(unpack4(qp,      hp,      qsh, hsh), xr[0]);
    const float d1 = metal::dot(unpack4(qp +  4, hp +  4, qsh, hsh), xr[1]);
    const float d2 = metal::dot(unpack4(qp +  8, hp +  8, qsh, hsh), xr[2]);
    const float d3 = metal::dot(unpack4(qp + 12, hp + 12, qsh, hsh), xr[3]);
    const float dl = scale(b, sub);
    {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      const float s = ((d0 + d1) + d2) + d3;
      return dl * s;
    }
  }
  static inline float4 deq4(device const uchar* b, uint j) {
    const uint sub = j >> 4, rem = j & 15u;
    return scale(b, sub) * unpack4(b + 32 + 32 * (sub >> 3) + 16 * (sub & 1) + rem,
                                   b + 16 * (sub & 1) + rem, sub & 6u, sub >> 1);
  }
  struct Block { half4 q[4]; float dl; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    const uint qsh = sub & 6u, hsh = sub >> 1;
    device const uchar* qp = b + 32 + 32 * (sub >> 3) + 16 * (sub & 1);
    device const uchar* hp = b + 16 * (sub & 1);
    return {{half4(unpack4(qp,      hp,      qsh, hsh)),
             half4(unpack4(qp +  4, hp +  4, qsh, hsh)),
             half4(unpack4(qp +  8, hp +  8, qsh, hsh)),
             half4(unpack4(qp + 12, hp + 12, qsh, hsh))},
            scale(b, sub)};
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float d0 = metal::dot(float4(u.q[0]), xr[0]);
    const float d1 = metal::dot(float4(u.q[1]), xr[1]);
    const float d2 = metal::dot(float4(u.q[2]), xr[2]);
    const float d3 = metal::dot(float4(u.q[3]), xr[3]);
    {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      const float s = ((d0 + d1) + d2) + d3;
      const float prod = u.dl * s;
      return acc + prod;
    }
  }
};

// ---------------- Q2_K: {u8 scales[16]; u8 qs[64]; half d, dmin} 84 B. 16 lanes -> 16 contiguous elements/lane -------
struct QB_Q2K {
  static constexpr constant int QK = 256, BB = 84, LPB = 16, EPL = 16, X4 = 5;
  static constexpr constant bool HAS_RAW_HDR = false;
  static constexpr constant bool EXACT_DOT_B = true;
  static inline ushort pos(ushort sub, ushort i) { return 16 * sub + i; }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) {
    device const float4* p = (device const float4*)(xb + 16 * sub);
    xr[0] = p[0]; xr[1] = p[1]; xr[2] = p[2]; xr[3] = p[3];
    xr[4] = float4(metal::dot((xr[0] + xr[1]) + (xr[2] + xr[3]), float4(1.f)), 0.f, 0.f, 0.f);
  }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
    threadgroup const float4* p = (threadgroup const float4*)(xb + 16 * sub);
    xr[0] = p[0]; xr[1] = p[1]; xr[2] = p[2]; xr[3] = p[3];
    xr[4] = float4(metal::dot((xr[0] + xr[1]) + (xr[2] + xr[3]), float4(1.f)), 0.f, 0.f, 0.f);
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const uint sb = b[sub], sh = sub & 6u;
    const float dl = q_ldh(b + 80) * float(sb & 0xFu), ml = q_ldh(b + 82) * float(sb >> 4);
    device const uchar* qp = b + 16 + 32 * (sub >> 3) + 16 * (sub & 1);
    w[0] = dl * q_u8x4((q_ld32(qp)      >> sh) & 0x03030303u) - ml;
    w[1] = dl * q_u8x4((q_ld32(qp +  4) >> sh) & 0x03030303u) - ml;
    w[2] = dl * q_u8x4((q_ld32(qp +  8) >> sh) & 0x03030303u) - ml;
    w[3] = dl * q_u8x4((q_ld32(qp + 12) >> sh) & 0x03030303u) - ml;
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    const uint sb = b[sub], sh = sub & 6u;
    device const uchar* qp = b + 16 + 32 * (sub >> 3) + 16 * (sub & 1);
    const float d0 = metal::dot(q_u8x4((q_ld32(qp)      >> sh) & 0x03030303u), xr[0]);
    const float d1 = metal::dot(q_u8x4((q_ld32(qp +  4) >> sh) & 0x03030303u), xr[1]);
    const float d2 = metal::dot(q_u8x4((q_ld32(qp +  8) >> sh) & 0x03030303u), xr[2]);
    const float d3 = metal::dot(q_u8x4((q_ld32(qp + 12) >> sh) & 0x03030303u), xr[3]);
    const float dl = q_ldh(b + 80) * float(sb & 0xFu);
    const float ml = q_ldh(b + 82) * float(sb >> 4);
    {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      const float s = ((d0 + d1) + d2) + d3;
      return dl * s - ml * xr[4].x;
    }
  }
  static inline float4 deq4(device const uchar* b, uint j) {
    const uint sub = j >> 4, sh = sub & 6u, sb = b[sub];
    const float dl = q_ldh(b + 80) * float(sb & 0xFu), ml = q_ldh(b + 82) * float(sb >> 4);
    device const uchar* qp = b + 16 + 32 * (sub >> 3) + 16 * (sub & 1) + (j & 15u);
    return dl * q_u8x4((q_ld32(qp) >> sh) & 0x03030303u) - ml;
  }
  struct Block { half4 q[4]; float dl, ml; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    const uint sb = b[sub], sh = sub & 6u;
    device const uchar* qp = b + 16 + 32 * (sub >> 3) + 16 * (sub & 1);
    return {{half4(q_u8x4((q_ld32(qp)      >> sh) & 0x03030303u)),
             half4(q_u8x4((q_ld32(qp +  4) >> sh) & 0x03030303u)),
             half4(q_u8x4((q_ld32(qp +  8) >> sh) & 0x03030303u)),
             half4(q_u8x4((q_ld32(qp + 12) >> sh) & 0x03030303u))},
            q_ldh(b + 80) * float(sb & 0xFu), q_ldh(b + 82) * float(sb >> 4)};
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float d0 = metal::dot(float4(u.q[0]), xr[0]);
    const float d1 = metal::dot(float4(u.q[1]), xr[1]);
    const float d2 = metal::dot(float4(u.q[2]), xr[2]);
    const float d3 = metal::dot(float4(u.q[3]), xr[3]);
    {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      const float s = ((d0 + d1) + d2) + d3;
      const float term = u.dl * s - u.ml * xr[4].x;
      return acc + term;
    }
  }
};

// ---------------- IQ1_S {half d; qs[32]; u16 qh[8]} 50 B and IQ2_XXS {half d; u16 qs[32]} 66 B.
// L lanes per block (16 -> 2 grid groups per lane, 8 -> 4 groups = one sub-block),
// half-valued grid tables (one uint4 constant load per 8 weights, half->float conversion is free) ----
template <int L>
struct QB_IQ1S_T {
  static constexpr constant int QK = 256, BB = 50, LPB = L, EPL = 256 / L, X4 = 256 / L / 4 + 1, G = 256 / L / 8;
  static constexpr constant bool EXACT_DOT_B = false;
  static inline ushort pos(ushort sub, ushort i) { return EPL * sub + i; }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) {
    device const float4* p = (device const float4*)(xb + EPL * sub);
    float4 s = 0;
    for (int k = 0; k < EPL / 4; k++) { xr[k] = p[k]; s += xr[k]; }
    xr[EPL / 4] = float4(metal::dot(s, float4(1.f)), 0, 0, 0);
  }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
    threadgroup const float4* p = (threadgroup const float4*)(xb + EPL * sub);
    float4 s = 0;
    for (int k = 0; k < EPL / 4; k++) { xr[k] = p[k]; s += xr[k]; }
    xr[EPL / 4] = float4(metal::dot(s, float4(1.f)), 0, 0, 0);
  }
  static inline uint qsbytes(device const uchar* b, int ib, int l0) {
    return G == 4 ? q_ld32(b + 2 + 4 * ib) : G == 2 ? uint(q_ld16(b + 2 + 4 * ib + l0)) : uint(b[2 + 4 * ib + l0]);
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const int ib = (EPL * sub) >> 5, l0 = ((EPL * sub) & 31) >> 3;
    const uint qh = q_ld16(b + 34 + 2 * ib), qs = qsbytes(b, ib, l0);
    const float dl = q_ldh(b) * float(2 * ((qh >> 12) & 7) + 1), delta = (qh & 0x8000) ? -0.125f : 0.125f;
    for (int g = 0; g < G; g++) {
      const uint4 e = q_tbl4(q_iq1s_gridh, ((qs >> (8 * g)) & 0xFF) | (((qh >> (3 * (l0 + g))) & 7) << 8));
      w[2 * g] = dl * (float4(as_type<half4>(e.xy)) + delta);
      w[2 * g + 1] = dl * (float4(as_type<half4>(e.zw)) + delta);
    }
  }
  static constexpr constant bool HAS_RAW_HDR = true;
  struct RawHdr { half d; ushort qh; uint qs; };
  static inline RawHdr load_raw(device const uchar* b, ushort sub) {
    const int ib = (EPL * sub) >> 5, l0 = ((EPL * sub) & 31) >> 3;
    return RawHdr{as_type<half>(q_ld16(b)), q_ld16(b + 34 + 2 * ib), qsbytes(b, ib, l0)};
  }
  static inline float dot_raw(RawHdr h, ushort sub, thread const float4* xr) {
    const int l0 = ((EPL * sub) & 31) >> 3;
    const uint qh = uint(h.qh), qs = h.qs;
    float s = 0;
    for (int g = 0; g < G; g++) {
      const uint4 e = q_tbl4(q_iq1s_gridh, ((qs >> (8 * g)) & 0xFF) | (((qh >> (3 * (l0 + g))) & 7) << 8));
      s += metal::dot(float4(as_type<half4>(e.xy)), xr[2 * g]) + metal::dot(float4(as_type<half4>(e.zw)), xr[2 * g + 1]);
    }
    const float dl = float(h.d) * float(2 * ((qh >> 12) & 7) + 1);
    return dl * (s + ((qh & 0x8000) ? -0.125f : 0.125f) * xr[EPL / 4].x);
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    const int ib = (EPL * sub) >> 5, l0 = ((EPL * sub) & 31) >> 3;
    const uint qh = q_ld16(b + 34 + 2 * ib), qs = qsbytes(b, ib, l0);
    float s = 0;
    for (int g = 0; g < G; g++) {
      const uint4 e = q_tbl4(q_iq1s_gridh, ((qs >> (8 * g)) & 0xFF) | (((qh >> (3 * (l0 + g))) & 7) << 8));
      s += metal::dot(float4(as_type<half4>(e.xy)), xr[2 * g]) + metal::dot(float4(as_type<half4>(e.zw)), xr[2 * g + 1]);
    }
    const float dl = q_ldh(b) * float(2 * ((qh >> 12) & 7) + 1);
    return dl * (s + ((qh & 0x8000) ? -0.125f : 0.125f) * xr[EPL / 4].x);
  }  static inline float4 deq4(device const uchar* b, uint j) {
    const uint ib = j >> 5, gq = (j >> 3) & 3;
    const uint qh = q_ld16(b + 34 + 2 * ib), qs = b[2 + 4 * ib + gq];
    const float dl = q_ldh(b) * float(2 * ((qh >> 12) & 7) + 1), delta = (qh & 0x8000) ? -0.125f : 0.125f;
    const uint2 e = ((constant uint2*)q_iq1s_gridh)[2 * (qs | (((qh >> (3 * gq)) & 7) << 8)) + ((j >> 2) & 1)];
    return dl * (float4(as_type<half4>(e)) + delta);
  }
  struct Block { half4 h[2 * G]; float dl; half delta; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    const int ib = (EPL * sub) >> 5, l0 = ((EPL * sub) & 31) >> 3;
    const uint qh = q_ld16(b + 34 + 2 * ib), qs = qsbytes(b, ib, l0);
    Block u;
    for (int g = 0; g < G; g++) {
      const uint4 e = q_tbl4(q_iq1s_gridh, ((qs >> (8 * g)) & 0xFF) | (((qh >> (3 * (l0 + g))) & 7) << 8));
      u.h[2 * g] = as_type<half4>(e.xy); u.h[2 * g + 1] = as_type<half4>(e.zw);
    }
    u.dl = q_ldh(b) * float(2 * ((qh >> 12) & 7) + 1);
    u.delta = (qh & 0x8000) ? half(-0.125f) : half(0.125f);
    return u;
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    #pragma clang fp reassociate(off)
    const float d0 = metal::dot(float4(u.h[0]), xr[0]);
    const float d1 = metal::dot(float4(u.h[1]), xr[1]);
    const float d2 = metal::dot(float4(u.h[2]), xr[2]);
    const float d3 = metal::dot(float4(u.h[3]), xr[3]);
    const float inner = ((d0 + metal::fma(float(u.delta), xr[EPL / 4].x, d1)) + d2) + d3;
    return metal::fma(inner, u.dl, acc);
  }
};

template <int L>
struct QB_IQ2XXS_T {
  static constexpr constant int QK = 256, BB = 66, LPB = L, EPL = 256 / L, X4 = 256 / L / 4, G = 256 / L / 8;
  static constexpr constant bool EXACT_DOT_B = false;
  static inline ushort pos(ushort sub, ushort i) { return EPL * sub + i; }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) {
    device const float4* p = (device const float4*)(xb + EPL * sub);
    for (int k = 0; k < EPL / 4; k++) xr[k] = p[k];
  }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
    threadgroup const float4* p = (threadgroup const float4*)(xb + EPL * sub);
    for (int k = 0; k < EPL / 4; k++) xr[k] = p[k];
  }
  static inline uint idxbytes(device const uchar* b, int ib, int l0) {
    return G == 4 ? q_ld32(b + 2 + 8 * ib) : G == 2 ? uint(q_ld16(b + 2 + 8 * ib + l0)) : uint(b[2 + 8 * ib + l0]);
  }
  static inline uint4 sgrid(uint idx, uint a1, int l) {
    return q_tbl4(q_iq2xxs_gridh, idx) ^ q_iq2_sign_mask((a1 >> (7 * l)) & 127u);
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const int ib = (EPL * sub) >> 5, l0 = ((EPL * sub) & 31) >> 3;
    const uint a1 = q_ld32(b + 6 + 8 * ib), idx = idxbytes(b, ib, l0);
    const float db = q_ldh(b) * (0.5f + float(a1 >> 28)) * 0.25f;
    for (int g = 0; g < G; g++) {
      const uint4 e = sgrid((idx >> (8 * g)) & 0xFF, a1, l0 + g);
      w[2 * g] = db * float4(as_type<half4>(e.xy)); w[2 * g + 1] = db * float4(as_type<half4>(e.zw));
    }
  }
  static constexpr constant bool HAS_RAW_HDR = true;
  struct RawHdr { half d; uint a1, idx; };
  static inline RawHdr load_raw(device const uchar* b, ushort sub) {
    const int ib = (EPL * sub) >> 5, l0 = ((EPL * sub) & 31) >> 3;
    return RawHdr{as_type<half>(q_ld16(b)), q_ld32(b + 6 + 8 * ib), idxbytes(b, ib, l0)};
  }
  static inline float dot_raw(RawHdr h, ushort sub, thread const float4* xr) {
    const int l0 = ((EPL * sub) & 31) >> 3;
    if constexpr (G == 2) {
      const uint4 e0 = sgrid(h.idx & 0xFF, h.a1, l0);
      const uint4 e1 = sgrid((h.idx >> 8) & 0xFF, h.a1, l0 + 1);
      const float d0 = metal::dot(float4(as_type<half4>(e0.xy)), xr[0]);
      const float d1 = metal::dot(float4(as_type<half4>(e0.zw)), xr[1]);
      const float d2 = metal::dot(float4(as_type<half4>(e1.xy)), xr[2]);
      const float d3 = metal::dot(float4(as_type<half4>(e1.zw)), xr[3]);
      {
        #pragma clang fp reassociate(off)
        const float s = ((d0 + d1) + d2) + d3;
        return (s * (0.5f + float(h.a1 >> 28))) * (float(h.d) * 0.25f);
      }
    } else {
      float s = 0;
      for (int g = 0; g < G; g++) {
        const uint4 e = sgrid((h.idx >> (8 * g)) & 0xFF, h.a1, l0 + g);
        s += metal::dot(float4(as_type<half4>(e.xy)), xr[2 * g]) + metal::dot(float4(as_type<half4>(e.zw)), xr[2 * g + 1]);
      }
      return float(h.d) * (0.5f + float(h.a1 >> 28)) * 0.25f * s;
    }
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    const int ib = (EPL * sub) >> 5, l0 = ((EPL * sub) & 31) >> 3;
    const uint a1 = q_ld32(b + 6 + 8 * ib), idx = idxbytes(b, ib, l0);
    float s = 0;
    for (int g = 0; g < G; g++) {
      const uint4 e = sgrid((idx >> (8 * g)) & 0xFF, a1, l0 + g);
      s += metal::dot(float4(as_type<half4>(e.xy)), xr[2 * g]) + metal::dot(float4(as_type<half4>(e.zw)), xr[2 * g + 1]);
    }
    return q_ldh(b) * (0.5f + float(a1 >> 28)) * 0.25f * s;
  }
  static inline float4 deq4(device const uchar* b, uint j) {
    const uint ib = j >> 5, gq = (j >> 3) & 3, hf = (j >> 2) & 1;
    const uint a1 = q_ld32(b + 6 + 8 * ib), idx = b[2 + 8 * ib + gq];
    const uint s7 = (a1 >> (7 * gq)) & 127;
    const uint sb = ((s7 | ((popcount(s7) & 1u) << 7)) >> (4 * hf)) & 15u;
    const uint2 sm = uint2(((sb & 1u) << 15) | ((sb & 2u) << 30), ((sb & 4u) << 13) | ((sb & 8u) << 28));
    const uint2 e = ((constant uint2*)q_iq2xxs_gridh)[2 * idx + hf] ^ sm;
    return (q_ldh(b) * (0.5f + float(a1 >> 28)) * 0.25f) * float4(as_type<half4>(e));
  }
  struct Block { half4 h[2 * G]; float d4; half sc; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    const int ib = (EPL * sub) >> 5, l0 = ((EPL * sub) & 31) >> 3;
    const uint a1 = q_ld32(b + 6 + 8 * ib), idx = idxbytes(b, ib, l0);
    Block u;
    for (int g = 0; g < G; g++) {
      const uint4 e = sgrid((idx >> (8 * g)) & 0xFF, a1, l0 + g);
      u.h[2 * g] = as_type<half4>(e.xy); u.h[2 * g + 1] = as_type<half4>(e.zw);
    }
    u.d4 = q_ldh(b) * 0.25f;
    u.sc = half(0.5f + float(a1 >> 28));
    return u;
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float d0 = metal::dot(float4(u.h[0]), xr[0]);
    const float d1 = metal::dot(float4(u.h[1]), xr[1]);
    const float d2 = metal::dot(float4(u.h[2]), xr[2]);
    const float d3 = metal::dot(float4(u.h[3]), xr[3]);
    {
      #pragma clang fp reassociate(off)
      const float s = ((d0 + d1) + d2) + d3;
      return acc + (s * float(u.sc)) * u.d4;
    }
  }
};

// ---------------- IQ1_M {qs[32]; qh[16]; u16 scales[4]} 56 B. 16 lanes -> 16 elements (one scale half) per lane ----
struct QB_IQ1M {
  static constexpr constant int QK = 256, BB = 56, LPB = 16, EPL = 16, X4 = 5;
  static constexpr constant bool HAS_RAW_HDR = false;
  static constexpr constant bool EXACT_DOT_B = false;
  static inline ushort pos(ushort sub, ushort i) { return 16 * sub + i; }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) {
    device const float4* p = (device const float4*)(xb + 16 * sub);
    xr[0] = p[0]; xr[1] = p[1]; xr[2] = p[2]; xr[3] = p[3];
    const float4 one = 1.f;
    xr[4] = float4(metal::dot(xr[0] + xr[1], one), metal::dot(xr[2] + xr[3], one), 0.f, 0.f);
  }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
    threadgroup const float4* p = (threadgroup const float4*)(xb + 16 * sub);
    xr[0] = p[0]; xr[1] = p[1]; xr[2] = p[2]; xr[3] = p[3];
    const float4 one = 1.f;
    xr[4] = float4(metal::dot(xr[0] + xr[1], one), metal::dot(xr[2] + xr[3], one), 0.f, 0.f);
  }
  static inline float block_d(device const uchar* b, uint sc01, uint sc23) {
    const uint du = ((sc01 & 0x0000F000u) >> 12) | ((sc01 & 0xF0000000u) >> 24) |
                    ((sc23 & 0x0000F000u) >>  4) | ((sc23 & 0xF0000000u) >> 16);
    return float(as_type<half>(ushort(du)));
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const uint ib = sub >> 1, hf = sub & 1;
    const uint sc01 = *(device const uint*)(b + 48), sc23 = *(device const uint*)(b + 52);
    const float d = block_d(b, sc01, sc23);
    const uint sw = (((ib < 4 ? sc01 : sc23) >> (16 * ((ib >> 1) & 1))) >> (6 * (ib & 1) + 3 * hf)) & 7u;
    const float dl = d * float(2 * sw + 1);
    const uint qs = q_ld16(b + 4 * ib + 2 * hf);
    const uint qh = b[32 + 2 * ib + hf];
    const uint4 e0 = q_tbl4(q_iq1s_gridh, (qs & 0xFFu) | ((qh & 7u) << 8));
    const uint4 e1 = q_tbl4(q_iq1s_gridh, (qs >> 8) | (((qh >> 4) & 7u) << 8));
    const float d0 = (qh & 0x08u) ? -0.125f : 0.125f;
    const float d1 = (qh & 0x80u) ? -0.125f : 0.125f;
    w[0] = dl * (float4(as_type<half4>(e0.xy)) + d0);
    w[1] = dl * (float4(as_type<half4>(e0.zw)) + d0);
    w[2] = dl * (float4(as_type<half4>(e1.xy)) + d1);
    w[3] = dl * (float4(as_type<half4>(e1.zw)) + d1);
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    const uint ib = sub >> 1, hf = sub & 1;
    const uint sc01 = *(device const uint*)(b + 48), sc23 = *(device const uint*)(b + 52);
    const float d = block_d(b, sc01, sc23);
    const uint sw = (((ib < 4 ? sc01 : sc23) >> (16 * ((ib >> 1) & 1))) >> (6 * (ib & 1) + 3 * hf)) & 7u;
    const float dl = d * float(2 * sw + 1);
    const uint qs = q_ld16(b + 4 * ib + 2 * hf);
    const uint qh = b[32 + 2 * ib + hf];
    const uint4 e0 = q_tbl4(q_iq1s_gridh, (qs & 0xFFu) | ((qh & 7u) << 8));
    const uint4 e1 = q_tbl4(q_iq1s_gridh, (qs >> 8) | (((qh >> 4) & 7u) << 8));
    const float d0 = (qh & 0x08u) ? -0.125f : 0.125f;
    const float d1 = (qh & 0x80u) ? -0.125f : 0.125f;
    const float s = metal::dot(float4(as_type<half4>(e0.xy)), xr[0]) + metal::dot(float4(as_type<half4>(e0.zw)), xr[1]) +
                    metal::dot(float4(as_type<half4>(e1.xy)), xr[2]) + metal::dot(float4(as_type<half4>(e1.zw)), xr[3]) +
                    d0 * xr[4].x + d1 * xr[4].y;
    return dl * s;
  }
  static inline float4 deq4(device const uchar* b, uint j) {
    const uint ib = j >> 5, gq = (j >> 3) & 3, hf = gq >> 1;
    const uint sc01 = q_ld32(b + 48), sc23 = q_ld32(b + 52);
    const float d = block_d(b, sc01, sc23);
    const uint sw = (((ib < 4 ? sc01 : sc23) >> (16 * ((ib >> 1) & 1))) >> (6 * (ib & 1) + 3 * hf)) & 7u;
    const float dl = d * float(2 * sw + 1);
    const uint nib = (b[32 + 2 * ib + hf] >> (4 * (gq & 1))) & 0xFu;
    const float delta = (nib & 8u) ? -0.125f : 0.125f;
    const uint2 e = ((constant uint2*)q_iq1s_gridh)[2 * (b[4 * ib + gq] | ((nib & 7u) << 8)) + ((j >> 2) & 1)];
    return dl * (float4(as_type<half4>(e)) + delta);
  }
  struct Block { half4 h[4]; float dl, d0, d1; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    const uint ib = sub >> 1, hf = sub & 1;
    const uint sc01 = *(device const uint*)(b + 48), sc23 = *(device const uint*)(b + 52);
    const float d = block_d(b, sc01, sc23);
    const uint sw = (((ib < 4 ? sc01 : sc23) >> (16 * ((ib >> 1) & 1))) >> (6 * (ib & 1) + 3 * hf)) & 7u;
    const uint qs = q_ld16(b + 4 * ib + 2 * hf);
    const uint qh = b[32 + 2 * ib + hf];
    const uint4 e0 = q_tbl4(q_iq1s_gridh, (qs & 0xFFu) | ((qh & 7u) << 8));
    const uint4 e1 = q_tbl4(q_iq1s_gridh, (qs >> 8) | (((qh >> 4) & 7u) << 8));
    return {{as_type<half4>(e0.xy), as_type<half4>(e0.zw), as_type<half4>(e1.xy), as_type<half4>(e1.zw)},
            d * float(2 * sw + 1), (qh & 0x08u) ? -0.125f : 0.125f, (qh & 0x80u) ? -0.125f : 0.125f};
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float s = metal::dot(float4(u.h[0]), xr[0]) + metal::dot(float4(u.h[1]), xr[1]) +
                    metal::dot(float4(u.h[2]), xr[2]) + metal::dot(float4(u.h[3]), xr[3]) +
                    u.d0 * xr[4].x + u.d1 * xr[4].y;
    {
      #pragma clang fp reassociate(off)
      return acc + u.dl * s;
    }
  }
};

// ---------------- IQ2_XS {half d; u16 qs[32]; u8 scales[8]} 74 B. 16 lanes -> 16 elements (one scale nibble) ----
struct QB_IQ2XS {
  static constexpr constant int QK = 256, BB = 74, LPB = 16, EPL = 16, X4 = 4;
  static constexpr constant bool HAS_RAW_HDR = false;
  static constexpr constant bool EXACT_DOT_B = false;
  static inline ushort pos(ushort sub, ushort i) { return 16 * sub + i; }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) {
    device const float4* p = (device const float4*)(xb + 16 * sub);
    xr[0] = p[0]; xr[1] = p[1]; xr[2] = p[2]; xr[3] = p[3];
  }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
    threadgroup const float4* p = (threadgroup const float4*)(xb + 16 * sub);
    xr[0] = p[0]; xr[1] = p[1]; xr[2] = p[2]; xr[3] = p[3];
  }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const uint ib = sub >> 1, hf = sub & 1;
    const float db = q_ldh(b) * (0.5f + float((b[66 + ib] >> (4 * hf)) & 0xFu)) * 0.25f;
    const uint w01 = q_ld32(b + 2 + 8 * ib + 4 * hf);
    const uint w0 = w01 & 0xFFFFu, w1 = w01 >> 16;
    const uint4 e0 = q_tbl4(q_iq2xs_gridh, w0 & 511u) ^ q_iq2_sign_mask(w0 >> 9);
    const uint4 e1 = q_tbl4(q_iq2xs_gridh, w1 & 511u) ^ q_iq2_sign_mask(w1 >> 9);
    w[0] = db * float4(as_type<half4>(e0.xy)); w[1] = db * float4(as_type<half4>(e0.zw));
    w[2] = db * float4(as_type<half4>(e1.xy)); w[3] = db * float4(as_type<half4>(e1.zw));
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    const uint ib = sub >> 1, hf = sub & 1;
    const uint w01 = q_ld32(b + 2 + 8 * ib + 4 * hf);
    const uint w0 = w01 & 0xFFFFu, w1 = w01 >> 16;
    const uint4 e0 = q_tbl4(q_iq2xs_gridh, w0 & 511u) ^ q_iq2_sign_mask(w0 >> 9);
    const uint4 e1 = q_tbl4(q_iq2xs_gridh, w1 & 511u) ^ q_iq2_sign_mask(w1 >> 9);
    const float s = metal::dot(float4(as_type<half4>(e0.xy)), xr[0]) + metal::dot(float4(as_type<half4>(e0.zw)), xr[1]) +
                    metal::dot(float4(as_type<half4>(e1.xy)), xr[2]) + metal::dot(float4(as_type<half4>(e1.zw)), xr[3]);
    return q_ldh(b) * (0.5f + float((b[66 + ib] >> (4 * hf)) & 0xFu)) * 0.25f * s;
  }
  static inline float4 deq4(device const uchar* b, uint j) {
    const uint ib = j >> 5, gq = (j >> 3) & 3, hf = (j >> 2) & 1;
    const uint w = q_ld16(b + 2 + 8 * ib + 2 * gq);
    const uint s7 = w >> 9;
    const uint sb = ((s7 | ((popcount(s7) & 1u) << 7)) >> (4 * hf)) & 15u;
    const uint2 sm = uint2(((sb & 1u) << 15) | ((sb & 2u) << 30), ((sb & 4u) << 13) | ((sb & 8u) << 28));
    const uint2 e = ((constant uint2*)q_iq2xs_gridh)[2 * (w & 511u) + hf] ^ sm;
    const float db = q_ldh(b) * (0.5f + float((b[66 + ib] >> (4 * (gq >> 1))) & 0xFu)) * 0.25f;
    return db * float4(as_type<half4>(e));
  }
  struct Block { half4 h[4]; float db; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    const uint ib = sub >> 1, hf = sub & 1;
    const uint w01 = q_ld32(b + 2 + 8 * ib + 4 * hf);
    const uint w0 = w01 & 0xFFFFu, w1 = w01 >> 16;
    const uint4 e0 = q_tbl4(q_iq2xs_gridh, w0 & 511u) ^ q_iq2_sign_mask(w0 >> 9);
    const uint4 e1 = q_tbl4(q_iq2xs_gridh, w1 & 511u) ^ q_iq2_sign_mask(w1 >> 9);
    return {{as_type<half4>(e0.xy), as_type<half4>(e0.zw), as_type<half4>(e1.xy), as_type<half4>(e1.zw)},
            q_ldh(b) * (0.5f + float((b[66 + ib] >> (4 * hf)) & 0xFu)) * 0.25f};
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float s = metal::dot(float4(u.h[0]), xr[0]) + metal::dot(float4(u.h[1]), xr[1]) +
                    metal::dot(float4(u.h[2]), xr[2]) + metal::dot(float4(u.h[3]), xr[3]);
    {
      #pragma clang fp reassociate(off)
      return acc + u.db * s;
    }
  }
};

// ---------------- IQ2_S {half d; u8 qs[32]; u8 signs[32]; u8 qh[8]; u8 scales[8]} 82 B. 8 lanes -> 32 elements ----
struct QB_IQ2S {
  static constexpr constant int QK = 256, BB = 82, LPB = 8, EPL = 32, X4 = 8;
  static constexpr constant bool HAS_RAW_HDR = true;
  static constexpr constant bool EXACT_DOT_B = false;
  static inline ushort pos(ushort sub, ushort i) { return 32 * sub + i; }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) { q_load_x32(xb, sub, xr); }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) { q_load_x32_tg(xb, sub, xr); }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const float d = q_ldh(b);
    const uint sc = b[74 + sub];
    const float db0 = d * (0.5f + float(sc & 0xFu)) * 0.25f;
    const float db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
    half4 h[8];
    decode_h8(q_ld32(b + 2 + 4 * sub), q_ld32(b + 34 + 4 * sub), b[66 + sub], h);
    for (int k = 0; k < 4; k++) w[k] = db0 * float4(h[k]);
    for (int k = 4; k < 8; k++) w[k] = db1 * float4(h[k]);
  }
  struct RawHdr { half d; uint qs, sg; uchar qh, sc; };
  static inline RawHdr load_raw(device const uchar* b, ushort sub) {
    return RawHdr{as_type<half>(q_ld16(b)), q_ld32(b + 2 + 4 * sub), q_ld32(b + 34 + 4 * sub),
                  b[66 + sub], b[74 + sub]};
  }
  static inline float dot_raw(RawHdr h, ushort sub, thread const float4* xr) {
    (void)sub;
    half4 hv[8];
    decode_h8(h.qs, h.sg, uint(h.qh), hv);
    const float sum0 = q_dot4_tree(hv, xr);
    const float sum1 = q_dot4_tree(hv + 4, xr + 4);
    const float sc0 = 0.5f + float(uint(h.sc) & 0xFu), sc1 = 0.5f + float(uint(h.sc) >> 4);
    const float dscale = float(h.d) * 0.25f;
    {
      #pragma clang fp reassociate(off)
      return dscale * (sc0 * sum0 + sc1 * sum1);
    }
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    return dot_raw(load_raw(b, sub), sub, xr);
  }
  static inline float4 deq4(device const uchar* b, uint j) {
    const uint ib = j >> 5, gq = (j >> 3) & 3, hf = (j >> 2) & 1;
    const uint idx = uint(b[2 + 4 * ib + gq]) | (((uint(b[66 + ib]) >> (2 * gq)) & 3u) << 8);
    const ushort sb = ushort(b[34 + 4 * ib + gq] >> (4 * hf));
    const uint2 g = ((constant uint2*)q_iq2s_gridh)[2 * idx + hf];
    const float db = q_ldh(b) * (0.5f + float((b[74 + ib] >> (4 * (gq >> 1))) & 0xFu)) * 0.25f;
    return db * float4(q_sign_half4(g, sb, ushort4(15, 14, 13, 12)));
  }
  struct Block { half4 h[8]; float dscale; half sc0, sc1; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    Block u;
    decode_h8(q_ld32(b + 2 + 4 * sub), q_ld32(b + 34 + 4 * sub), b[66 + sub], u.h);
    const uint sc = b[74 + sub];
    u.dscale = q_ldh(b) * 0.25f;
    u.sc0 = half(0.5f + float(sc & 0xFu));
    u.sc1 = half(0.5f + float(sc >> 4));
    return u;
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float sum0 = q_dot4_tree(u.h, xr);
    const float sum1 = q_dot4_tree(u.h + 4, xr + 4);
    {
      #pragma clang fp reassociate(off)
      return acc + u.dscale * (float(u.sc0) * sum0 + float(u.sc1) * sum1);
    }
  }
 private:
  static inline void decode_h8(uint qs, uint sg, uint qh, thread half4* out) {
    const ushort s0 = ushort(sg), s1 = ushort(sg >> 16);
    const uint4 g0 = q_tbl4(q_iq2s_gridh, (qs & 0xFFu) | ((qh & 3u) << 8));
    const uint4 g1 = q_tbl4(q_iq2s_gridh, ((qs >> 8) & 0xFFu) | (((qh >> 2) & 3u) << 8));
    const uint4 g2 = q_tbl4(q_iq2s_gridh, ((qs >> 16) & 0xFFu) | (((qh >> 4) & 3u) << 8));
    const uint4 g3 = q_tbl4(q_iq2s_gridh, (qs >> 24) | (((qh >> 6) & 3u) << 8));
    out[0] = q_sign_half4(g0.xy, s0, ushort4(15, 14, 13, 12));
    out[1] = q_sign_half4(g0.zw, s0, ushort4(11, 10,  9,  8));
    out[2] = q_sign_half4(g1.xy, s0, ushort4( 7,  6,  5,  4));
    out[3] = q_sign_half4(g1.zw, s0, ushort4( 3,  2,  1,  0));
    out[4] = q_sign_half4(g2.xy, s1, ushort4(15, 14, 13, 12));
    out[5] = q_sign_half4(g2.zw, s1, ushort4(11, 10,  9,  8));
    out[6] = q_sign_half4(g3.xy, s1, ushort4( 7,  6,  5,  4));
    out[7] = q_sign_half4(g3.zw, s1, ushort4( 3,  2,  1,  0));
  }
};

// ---------------- IQ3_XXS {half d; u8 qs[64]; u32 aux[8]} 98 B. 8 lanes -> 32 elements (one sub-block) ----
// 2 KB half4 grid (q_iq3xxs_gridh) + register parity/ushort4 sign shifts (zero sign-table traffic) + 2x4-wide FMA.
struct QB_IQ3XXS {
  static constexpr constant int QK = 256, BB = 98, LPB = 8, EPL = 32, X4 = 8;
  static constexpr constant bool HAS_RAW_HDR = true;
  static constexpr constant bool EXACT_DOT_B = false;
  static inline ushort pos(ushort sub, ushort i) { return 32 * sub + i; }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) { q_load_x32(xb, sub, xr); }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) { q_load_x32_tg(xb, sub, xr); }
  static inline ushort parity8(uint s7) { return ushort(s7 | ((popcount(s7) & 1u) << 7)); }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const uint q0 = q_ld32(b + 2 + 8 * sub), q1 = q_ld32(b + 6 + 8 * sub), aux = q_ld32(b + 66 + 4 * sub);
    const float db = q_ldh(b) * (0.5f + float(aux >> 28)) * 0.5f;
    half4 h[8];
    decode_h8(q0, q1, aux, h);
    for (int k = 0; k < 8; k++) w[k] = db * float4(h[k]);
  }
  struct RawHdr { half d; uint q0, q1, aux; };
  static inline RawHdr load_raw(device const uchar* b, ushort sub) {
    return RawHdr{as_type<half>(q_ld16(b)), q_ld32(b + 2 + 8 * sub), q_ld32(b + 6 + 8 * sub),
                  q_ld32(b + 66 + 4 * sub)};
  }
  static inline float dot_raw(RawHdr h, ushort sub, thread const float4* xr) {
    (void)sub;
    half4 hv[8];
    decode_h8(h.q0, h.q1, h.aux, hv);
    const float sum = q_dot8_tree(hv, xr);
    const float db = float(h.d) * (0.5f + float(h.aux >> 28)) * 0.5f;
    {
      #pragma clang fp reassociate(off)
      return db * sum;
    }
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    return dot_raw(load_raw(b, sub), sub, xr);
  }
  static inline float4 deq4(device const uchar* b, uint j) {
    const uint ib = j >> 5, l = (j >> 3) & 3, hf = (j >> 2) & 1;
    const uint aux = q_ld32(b + 66 + 4 * ib);
    const uint gidx = b[2 + 8 * ib + 2 * l + hf];
    const ushort s8 = parity8((aux >> (7 * l)) & 127u);
    const half4 hv = q_sign_half4(q_tbl2(q_iq3xxs_gridh, gidx), ushort(s8 >> (4 * hf)), ushort4(15, 14, 13, 12));
    return (q_ldh(b) * (0.5f + float(aux >> 28)) * 0.5f) * float4(hv);
  }
  struct Block { half4 h[8]; float db; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    const uint q0 = q_ld32(b + 2 + 8 * sub), q1 = q_ld32(b + 6 + 8 * sub), aux = q_ld32(b + 66 + 4 * sub);
    Block u;
    decode_h8(q0, q1, aux, u.h);
    u.db = q_ldh(b) * (0.5f + float(aux >> 28)) * 0.5f;
    return u;
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float sum = q_dot8_tree(u.h, xr);
    {
      #pragma clang fp reassociate(off)
      return acc + u.db * sum;
    }
  }
 private:
  static inline void decode_h8(uint q0, uint q1, uint aux, thread half4* out) {
    const uint2 g0 = q_tbl2(q_iq3xxs_gridh, q0 & 0xFFu);
    const uint2 g1 = q_tbl2(q_iq3xxs_gridh, (q0 >> 8) & 0xFFu);
    const uint2 g2 = q_tbl2(q_iq3xxs_gridh, (q0 >> 16) & 0xFFu);
    const uint2 g3 = q_tbl2(q_iq3xxs_gridh, q0 >> 24);
    const uint2 g4 = q_tbl2(q_iq3xxs_gridh, q1 & 0xFFu);
    const uint2 g5 = q_tbl2(q_iq3xxs_gridh, (q1 >> 8) & 0xFFu);
    const uint2 g6 = q_tbl2(q_iq3xxs_gridh, (q1 >> 16) & 0xFFu);
    const uint2 g7 = q_tbl2(q_iq3xxs_gridh, q1 >> 24);
    const ushort s0 = parity8(aux & 127u), s1 = parity8((aux >> 7) & 127u);
    const ushort s2 = parity8((aux >> 14) & 127u), s3 = parity8((aux >> 21) & 127u);
    out[0] = q_sign_half4(g0, s0, ushort4(15, 14, 13, 12));
    out[1] = q_sign_half4(g1, s0, ushort4(11, 10,  9,  8));
    out[2] = q_sign_half4(g2, s1, ushort4(15, 14, 13, 12));
    out[3] = q_sign_half4(g3, s1, ushort4(11, 10,  9,  8));
    out[4] = q_sign_half4(g4, s2, ushort4(15, 14, 13, 12));
    out[5] = q_sign_half4(g5, s2, ushort4(11, 10,  9,  8));
    out[6] = q_sign_half4(g6, s3, ushort4(15, 14, 13, 12));
    out[7] = q_sign_half4(g7, s3, ushort4(11, 10,  9,  8));
  }
};

// ---------------- IQ3_S {half d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]} 110 B. 8 lanes -> 32 elems ----
// 4 KB half4 grid (q_iq3s_gridh) + 16-bit ushort4 sign shifts; 32-bit coalesced qs/signs loads.
struct QB_IQ3S {
  static constexpr constant int QK = 256, BB = 110, LPB = 8, EPL = 32, X4 = 8;
  static constexpr constant bool HAS_RAW_HDR = true;
  static constexpr constant bool EXACT_DOT_B = false;
  static inline ushort pos(ushort sub, ushort i) { return 32 * sub + i; }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) { q_load_x32(xb, sub, xr); }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) { q_load_x32_tg(xb, sub, xr); }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const uint sc4 = (uint(b[106 + (sub >> 1)]) >> (4 * (sub & 1))) & 0xFu;
    const float db = q_ldh(b) * float(1u + 2u * sc4) * 0.25f;
    half4 h[8];
    decode_h8(q_ld32(b + 2 + 8 * sub), q_ld32(b + 6 + 8 * sub), b[66 + sub], q_ld32(b + 74 + 4 * sub), h);
    for (int k = 0; k < 8; k++) w[k] = db * float4(h[k]);
  }
  struct RawHdr { half d; uint q0, q1, sg; uchar qh, sc; };
  static inline RawHdr load_raw(device const uchar* b, ushort sub) {
    return RawHdr{as_type<half>(q_ld16(b)), q_ld32(b + 2 + 8 * sub), q_ld32(b + 6 + 8 * sub),
                  q_ld32(b + 74 + 4 * sub), b[66 + sub], b[106 + (sub >> 1)]};
  }
  static inline float dot_raw(RawHdr h, ushort sub, thread const float4* xr) {
    half4 hv[8];
    decode_h8(h.q0, h.q1, uint(h.qh), h.sg, hv);
    const float sum = q_dot8_tree(hv, xr);
    const uint sc4 = (uint(h.sc) >> (4 * (sub & 1))) & 0xFu;
    const float db = float(h.d) * float(1u + 2u * sc4) * 0.25f;
    {
      #pragma clang fp reassociate(off)
      return db * sum;
    }
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    return dot_raw(load_raw(b, sub), sub, xr);
  }
  static inline float4 deq4(device const uchar* b, uint j) {
    const uint ib = j >> 5, q4 = (j >> 2) & 7;
    const uint idx = uint(b[2 + 8 * ib + q4]) | (((uint(b[66 + ib]) >> q4) & 1u) << 8);
    const ushort sb = ushort((uint(b[74 + 4 * ib + (q4 >> 1)]) >> (4 * (q4 & 1))) & 15u);
    const uint sc4 = (uint(b[106 + (ib >> 1)]) >> (4 * (ib & 1))) & 0xFu;
    const float db = q_ldh(b) * float(1u + 2u * sc4) * 0.25f;
    return db * float4(q_sign_half4(q_tbl2(q_iq3s_gridh, idx), sb, ushort4(15, 14, 13, 12)));
  }
  struct Block { half4 h[8]; float db; };
  static inline Block unpack(device const uchar* b, ushort sub) {
    const uint sc4 = (uint(b[106 + (sub >> 1)]) >> (4 * (sub & 1))) & 0xFu;
    Block u;
    decode_h8(q_ld32(b + 2 + 8 * sub), q_ld32(b + 6 + 8 * sub), b[66 + sub], q_ld32(b + 74 + 4 * sub), u.h);
    u.db = q_ldh(b) * float(1u + 2u * sc4) * 0.25f;
    return u;
  }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float sum = q_dot8_tree(u.h, xr);
    {
      #pragma clang fp reassociate(off)
      return acc + u.db * sum;
    }
  }
 private:
  static inline void decode_h8(uint q0, uint q1, uint qh, uint sg, thread half4* out) {
    const ushort s0 = ushort(sg), s1 = ushort(sg >> 16);
    const uint2 g0 = q_tbl2(q_iq3s_gridh, (q0 & 0xFFu) | ((qh & 1u) << 8));
    const uint2 g1 = q_tbl2(q_iq3s_gridh, ((q0 >> 8) & 0xFFu) | (((qh >> 1) & 1u) << 8));
    const uint2 g2 = q_tbl2(q_iq3s_gridh, ((q0 >> 16) & 0xFFu) | (((qh >> 2) & 1u) << 8));
    const uint2 g3 = q_tbl2(q_iq3s_gridh, (q0 >> 24) | (((qh >> 3) & 1u) << 8));
    const uint2 g4 = q_tbl2(q_iq3s_gridh, (q1 & 0xFFu) | (((qh >> 4) & 1u) << 8));
    const uint2 g5 = q_tbl2(q_iq3s_gridh, ((q1 >> 8) & 0xFFu) | (((qh >> 5) & 1u) << 8));
    const uint2 g6 = q_tbl2(q_iq3s_gridh, ((q1 >> 16) & 0xFFu) | (((qh >> 6) & 1u) << 8));
    const uint2 g7 = q_tbl2(q_iq3s_gridh, (q1 >> 24) | (((qh >> 7) & 1u) << 8));
    out[0] = q_sign_half4(g0, s0, ushort4(15, 14, 13, 12));
    out[1] = q_sign_half4(g1, s0, ushort4(11, 10,  9,  8));
    out[2] = q_sign_half4(g2, s0, ushort4( 7,  6,  5,  4));
    out[3] = q_sign_half4(g3, s0, ushort4( 3,  2,  1,  0));
    out[4] = q_sign_half4(g4, s1, ushort4(15, 14, 13, 12));
    out[5] = q_sign_half4(g5, s1, ushort4(11, 10,  9,  8));
    out[6] = q_sign_half4(g6, s1, ushort4( 7,  6,  5,  4));
    out[7] = q_sign_half4(g7, s1, ushort4( 3,  2,  1,  0));
  }
};

// ---------------- Q1_0 {half d; u8 qs[16]} 18 B / 128 elems. 4 lanes -> 32 elements (4 B) per lane ----
// 4 KB half8 LUT (q_q1_0_gridh: 1 byte -> 8 x +/-1.0h) + 32-bit coalesced qs load + 1/4 d-load overhead.
struct QB_Q1_0 {
  static constexpr constant int QK = 128, BB = 18, LPB = 4, EPL = 32, X4 = 8;
  static constexpr constant bool HAS_RAW_HDR = true;
  static constexpr constant bool EXACT_DOT_B = true;
  static inline ushort pos(ushort sub, ushort i) { return 32 * sub + i; }
  static inline void load_x(device const float* xb, ushort sub, thread float4* xr) { q_load_x32(xb, sub, xr); }
  static inline void load_x_tg(threadgroup const float* xb, ushort sub, thread float4* xr) { q_load_x32_tg(xb, sub, xr); }
  static inline void deq(device const uchar* b, ushort sub, thread float4* w) {
    const float d = q_ldh(b);
    const uint qs = q_ld32(b + 2 + 4 * sub);
    if (q_use_alu_lut()) {
      const float4 dv = float4(d);
      const uint nq = ~qs;
      for (int k = 0; k < 8; k++) w[k] = q_sign_xor4(dv, nq >> (4 * k));
      return;
    }
    const uint4 e0 = q_tbl4(q_q1_0_gridh, qs & 0xFFu);
    const uint4 e1 = q_tbl4(q_q1_0_gridh, (qs >> 8) & 0xFFu);
    const uint4 e2 = q_tbl4(q_q1_0_gridh, (qs >> 16) & 0xFFu);
    const uint4 e3 = q_tbl4(q_q1_0_gridh, qs >> 24);
    w[0] = d * float4(as_type<half4>(e0.xy)); w[1] = d * float4(as_type<half4>(e0.zw));
    w[2] = d * float4(as_type<half4>(e1.xy)); w[3] = d * float4(as_type<half4>(e1.zw));
    w[4] = d * float4(as_type<half4>(e2.xy)); w[5] = d * float4(as_type<half4>(e2.zw));
    w[6] = d * float4(as_type<half4>(e3.xy)); w[7] = d * float4(as_type<half4>(e3.zw));
  }
  struct RawHdr { half d; ushort q0, q1; };
  static inline RawHdr load_raw(device const uchar* b, ushort sub) {
    return RawHdr{as_type<half>(q_ld16(b)), q_ld16(b + 2 + 4 * sub), q_ld16(b + 4 + 4 * sub)};
  }
  static inline float dot_raw(RawHdr h, ushort sub, thread const float4* xr) {
    (void)sub;
    if (q_use_alu_lut()) {
      const uint nq0 = ~uint(h.q0), nq1 = ~uint(h.q1);
      {
        #pragma clang fp reassociate(off)
        float4 acc = q_sign_xor4(xr[0], nq0);
        acc += q_sign_xor4(xr[1], nq0 >> 4);
        acc += q_sign_xor4(xr[2], nq0 >> 8);
        acc += q_sign_xor4(xr[3], nq0 >> 12);
        acc += q_sign_xor4(xr[4], nq1);
        acc += q_sign_xor4(xr[5], nq1 >> 4);
        acc += q_sign_xor4(xr[6], nq1 >> 8);
        acc += q_sign_xor4(xr[7], nq1 >> 12);
        return float(h.d) * ((acc.x + acc.y) + (acc.z + acc.w));
      }
    }
    const uint4 e0 = q_tbl4(q_q1_0_gridh, uint(h.q0) & 0xFFu);
    const uint4 e1 = q_tbl4(q_q1_0_gridh, uint(h.q0) >> 8);
    const uint4 e2 = q_tbl4(q_q1_0_gridh, uint(h.q1) & 0xFFu);
    const uint4 e3 = q_tbl4(q_q1_0_gridh, uint(h.q1) >> 8);
    {
      #pragma clang fp reassociate(off)
      float4 acc = float4(as_type<half4>(e0.xy)) * xr[0];
      acc = metal::fma(float4(as_type<half4>(e0.zw)), xr[1], acc);
      acc = metal::fma(float4(as_type<half4>(e1.xy)), xr[2], acc);
      acc = metal::fma(float4(as_type<half4>(e1.zw)), xr[3], acc);
      acc = metal::fma(float4(as_type<half4>(e2.xy)), xr[4], acc);
      acc = metal::fma(float4(as_type<half4>(e2.zw)), xr[5], acc);
      acc = metal::fma(float4(as_type<half4>(e3.xy)), xr[6], acc);
      acc = metal::fma(float4(as_type<half4>(e3.zw)), xr[7], acc);
      return float(h.d) * ((acc.x + acc.y) + (acc.z + acc.w));
    }
  }
  static inline float dot(device const uchar* b, ushort sub, thread const float4* xr) {
    return dot_raw(load_raw(b, sub), sub, xr);
  }
  static inline float4 deq4(device const uchar* b, uint j) {
    const uint db = as_type<uint>(q_ldh(b));
    const uint nq = ~(uint(b[2 + (j >> 3)]) >> (j & 4));
    return as_type<float4>(uint4(db) ^ ((uint4(nq) << uint4(31, 30, 29, 28)) & uint4(0x80000000u)));
  }
  using Block = RawHdr;
  static inline Block unpack(device const uchar* b, ushort sub) { return load_raw(b, sub); }
  static inline float dot_b(thread const Block& u, thread const float4* xr, float acc) {
    const float v = dot_raw(u, 0, xr);
    {
      #pragma clang fp reassociate(off)
      return acc + v;
    }
  }
};

// production choice (bench_qmatvec: 16 lanes beat 8 on the expert shapes; half tables beat int8 + convert by ~30%)
typedef QB_IQ1S_T<16> QB_IQ1S;
typedef QB_IQ2XXS_T<16> QB_IQ2XXS;
