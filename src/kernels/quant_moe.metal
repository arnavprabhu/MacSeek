// Fused MoE decode (one token), decoupled into routed-only and shared-only kernels so adding a routed or shared
// quant type is O(1) instead of R x S Cartesian instantiation.
//   q_moe_gu_[t_]r_<QR>_r<NR>  : routed experts gate+up+SwiGLU -> h[0..n_routed)[inter]
//   q_moe_gu_s_<QS>_r<NR>      : shared expert gate+up+SwiGLU  -> h[n_routed][inter] (weight 1)
//   q_moe_down_[t_]r_<QR>_r<NR>: y += sum_{e < n_routed} down_e . h[e]
//   q_moe_down_s_<QS>_r<NR>    : y += down_shared . h[n_routed]
#include "quant_blocks.h"

struct QMoeArgs {
  uint n_routed;     // routed experts (0..6)
  uint has_shared;   // 1 if the shared expert is present (also indexes shared row in h)
  uint dim;          // 5120 (gate/up cols, down rows)
  uint inter;        // 2304 (gate/up rows, down cols)
  uint rb_gu_r, rb_d_r, rb_gu_s, rb_d_s;  // row bytes: routed gate/up, routed down, shared gate/up, shared down
  uint ksplit;       // simdgroups splitting K per threadgroup
  uint tiles;        // threadgroups per expert (q_moe_gu)
  uint overwrite;    // 1: y[row] = acc[r] instead of y[row] += acc[r] (eliminates fill0(sub) before shared down)
  uint pad;
  uint gu_filter;    // q_moe_gu_t_r_uM/uM8 nu filter: 0 = all nu>=2, 1 = only nu 2..4 (MT=4), 2 = only nu>=5 (MT=8)
};

template <typename T>
static inline T q_pick6(uint e, T a0, T a1, T a2, T a3, T a4, T a5) {
  return e == 0 ? a0 : e == 1 ? a1 : e == 2 ? a2 : e == 3 ? a3 : e == 4 ? a4 : a5;
}

static inline float q_swiglu(float g, float u, float w) {
  g = min(g, 10.f);
  u = clamp(u, -10.f, 10.f);
  return g / (1.f + exp(-g)) * u * w;
}

template <typename Q, int NR>
static inline void q_gu_rows(device const uchar* G, device const uchar* U, uint row_bytes, uint rows, uint row0,
                             device const float* x, uint cols, ushort kk, ushort ks, ushort lane,
                             thread float* ag, thread float* au) {
  constexpr ushort BPI = 32 / Q::LPB;
  const ushort sub = lane % Q::LPB, slot = lane / Q::LPB;
  const uint nb = cols / Q::QK;
  for (int r = 0; r < NR; r++) { ag[r] = 0.f; au[r] = 0.f; }
  ulong roff[NR];
  _Pragma("unroll") for (int r = 0; r < NR; r++) roff[r] = (ulong)min(row0 + r, rows - 1) * row_bytes;
  for (uint ib = kk * BPI + slot; ib < nb; ib += ks * BPI) {
    float4 xr[Q::X4];
    Q::load_x(x + ib * Q::QK, sub, xr);
    const ulong boff = (ulong)ib * Q::BB;
    if constexpr (Q::HAS_RAW_HDR) {
      if (q_raw_hdr_enabled<Q>()) {
        typename Q::RawHdr hg[NR], hu[NR];
        _Pragma("unroll") for (int r = 0; r < NR; r++) {
          hg[r] = Q::load_raw(G + roff[r] + boff, sub);
          hu[r] = Q::load_raw(U + roff[r] + boff, sub);
        }
        _Pragma("unroll") for (int r = 0; r < NR; r++) {
          ag[r] += Q::dot_raw(hg[r], sub, xr);
          au[r] += Q::dot_raw(hu[r], sub, xr);
        }
      } else {
        for (int r = 0; r < NR; r++) {
          ag[r] += Q::dot(G + roff[r] + boff, sub, xr);
          au[r] += Q::dot(U + roff[r] + boff, sub, xr);
        }
      }
    } else {
      for (int r = 0; r < NR; r++) {
        ag[r] += Q::dot(G + roff[r] + boff, sub, xr);
        au[r] += Q::dot(U + roff[r] + boff, sub, xr);
      }
    }
  }
  for (int r = 0; r < NR; r++) { ag[r] = simd_sum(ag[r]); au[r] = simd_sum(au[r]); }
}

template <int NR>
static inline void q_gu_epilogue(thread float* ag, thread float* au, float w, uint row0, uint inter,
                                 device float* h_row, threadgroup float* red, ushort rs, ushort kk, ushort ks,
                                 ushort lane) {
  if (ks > 1) {
    if (lane == 0) for (int r = 0; r < NR; r++) {
      red[((rs * NR + r) * 2 + 0) * ks + kk] = ag[r];
      red[((rs * NR + r) * 2 + 1) * ks + kk] = au[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk != 0) return;
    for (int r = 0; r < NR; r++) {
      float sg_ = 0, su = 0;
      for (ushort k = 0; k < ks; k++) {
        sg_ += red[((rs * NR + r) * 2) * ks + k];
        su += red[((rs * NR + r) * 2 + 1) * ks + k];
      }
      ag[r] = sg_; au[r] = su;
    }
  }
  if (lane == 0) {
    for (int r = 0; r < NR; r++) {
      const uint row = row0 + r;
      if (row < inter) h_row[row] = q_swiglu(ag[r], au[r], w);
    }
  }
}

template <int NR>
static inline void q_down_epilogue(thread float* acc, uint row0, uint dim, device float* y, threadgroup float* red,
                                   ushort rs, ushort kk, ushort ks, ushort lane, bool overwrite = false) {
  for (int r = 0; r < NR; r++) acc[r] = simd_sum(acc[r]);
  if (ks > 1) {
    if (lane == 0) for (int r = 0; r < NR; r++) red[(rs * NR + r) * ks + kk] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk != 0) return;
    for (int r = 0; r < NR; r++) {
      float s = 0;
      for (ushort k = 0; k < ks; k++) s += red[(rs * NR + r) * ks + k];
      acc[r] = s;
    }
  }
  if (lane == 0)
    for (int r = 0; r < NR; r++) {
      const uint row = row0 + r;
      if (row < dim) {
        if (overwrite) y[row] = acc[r];
        else y[row] += acc[r];
      }
    }
}

// ---------------- slot-bound routed kernels ----------------
template <typename QR, int NR>
kernel void q_moe_gu_r(device const float* x [[buffer(0)]], device float* h [[buffer(1)]],
                       constant QMoeArgs& a [[buffer(2)]], device const float* wts [[buffer(3)]],
                       device const uchar* g0 [[buffer(4)]], device const uchar* g1 [[buffer(5)]],
                       device const uchar* g2 [[buffer(6)]], device const uchar* g3 [[buffer(7)]],
                       device const uchar* g4 [[buffer(8)]], device const uchar* g5 [[buffer(9)]],
                       device const uchar* u0 [[buffer(10)]], device const uchar* u1 [[buffer(11)]],
                       device const uchar* u2 [[buffer(12)]], device const uchar* u3 [[buffer(13)]],
                       device const uchar* u4 [[buffer(14)]], device const uchar* u5 [[buffer(15)]],
                       threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                       ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint e = tg / a.tiles;
  const uint row0 = ((tg % a.tiles) * rsg + rs) * NR;
  float ag[NR], au[NR];
  q_gu_rows<QR, NR>(q_pick6(e, g0, g1, g2, g3, g4, g5), q_pick6(e, u0, u1, u2, u3, u4, u5), a.rb_gu_r, a.inter, row0,
                    x, a.dim, kk, ks, lane, ag, au);
  q_gu_epilogue<NR>(ag, au, wts[e], row0, a.inter, h + e * a.inter, red, rs, kk, ks, lane);
}

template <typename QR, int NR>
kernel void q_moe_down_r(device const float* h [[buffer(0)]], device float* y [[buffer(1)]],
                         constant QMoeArgs& a [[buffer(2)]],
                         device const uchar* d0 [[buffer(4)]], device const uchar* d1 [[buffer(5)]],
                         device const uchar* d2 [[buffer(6)]], device const uchar* d3 [[buffer(7)]],
                         device const uchar* d4 [[buffer(8)]], device const uchar* d5 [[buffer(9)]],
                         threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                         ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = (tg * rsg + rs) * NR;
  float acc[NR];
  for (int r = 0; r < NR; r++) acc[r] = 0.f;
  constexpr ushort BPI = 32 / QR::LPB;
  const ushort sub = lane % QR::LPB, slot = lane / QR::LPB;
  const uint nb = a.inter / QR::QK, nu = nb * a.n_routed;
  const uint step = ks * BPI;
  uint u = kk * BPI + slot;
  uint e = u / nb, ib = u - e * nb;
  for (; u < nu; u += step) {
    device const uchar* D = q_pick6(e, d0, d1, d2, d3, d4, d5);
    float4 xr[QR::X4];
    QR::load_x(h + e * a.inter + ib * QR::QK, sub, xr);
    if constexpr (QR::HAS_RAW_HDR) {
      if (q_raw_hdr_enabled<QR>()) {
        typename QR::RawHdr rh[NR];
        _Pragma("unroll") for (int r = 0; r < NR; r++)
          rh[r] = QR::load_raw(D + (ulong)min(row0 + r, a.dim - 1) * a.rb_d_r + ib * QR::BB, sub);
        _Pragma("unroll") for (int r = 0; r < NR; r++) acc[r] += QR::dot_raw(rh[r], sub, xr);
      } else {
        for (int r = 0; r < NR; r++)
          acc[r] += QR::dot(D + (ulong)min(row0 + r, a.dim - 1) * a.rb_d_r + ib * QR::BB, sub, xr);
      }
    } else {
      for (int r = 0; r < NR; r++)
        acc[r] += QR::dot(D + (ulong)min(row0 + r, a.dim - 1) * a.rb_d_r + ib * QR::BB, sub, xr);
    }
    ib += step;
    if (ib >= nb) { ib -= nb; e++; }
  }
  q_down_epilogue<NR>(acc, row0, a.dim, y, red, rs, kk, ks, lane, false);
}

// ---------------- pointer-table routed kernels ----------------
struct QDecPtr { device const uchar* g; device const uchar* u; device const uchar* d; };

template <typename QR, int NR>
kernel void q_moe_gu_t_r(device const float* x [[buffer(0)]], device float* h [[buffer(1)]],
                         constant QMoeArgs& a [[buffer(2)]], device const float* wts [[buffer(3)]],
                         device const QDecPtr* tbl [[buffer(4)]],
                         threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                         ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint e = tg / a.tiles;
  const uint row0 = ((tg % a.tiles) * rsg + rs) * NR;
  float ag[NR], au[NR];
  q_gu_rows<QR, NR>(tbl[e].g, tbl[e].u, a.rb_gu_r, a.inter, row0, x, a.dim, kk, ks, lane, ag, au);
  q_gu_epilogue<NR>(ag, au, wts[e], row0, a.inter, h + e * a.inter, red, rs, kk, ks, lane);
}

template <typename QR, int NR>
static inline void q_moe_down_t_r_impl(device const float* h, device float* y, constant QMoeArgs& a,
                                       device const QDecPtr* tbl, threadgroup float* red, uint row0,
                                       ushort rs, ushort kk, ushort ks, ushort lane) {
  float acc[NR];
  for (int r = 0; r < NR; r++) acc[r] = 0.f;
  constexpr ushort BPI = 32 / QR::LPB;
  const ushort sub = lane % QR::LPB, slot = lane / QR::LPB;
  const uint nb = a.inter / QR::QK, nu = nb * a.n_routed;
  const uint step = ks * BPI;
  uint u = kk * BPI + slot;
  uint e = u / nb, ib = u - e * nb;
  const ulong rbase = (ulong)min(row0, a.dim - 1) * a.rb_d_r;
  const uint rstride = (row0 + NR <= a.dim) ? a.rb_d_r : 0u;
  device const uchar* D = u < nu ? tbl[e].d : nullptr;
  for (; u < nu; u += step) {
    float4 xr[QR::X4];
    QR::load_x(h + e * a.inter + ib * QR::QK, sub, xr);
    device const uchar* D0 = D + rbase + (ulong)ib * QR::BB;
    if constexpr (QR::HAS_RAW_HDR) {
      if (q_raw_hdr_enabled<QR>()) {
        typename QR::RawHdr rh[NR];
        _Pragma("unroll") for (int r = 0; r < NR; r++) rh[r] = QR::load_raw(D0 + (ulong)r * rstride, sub);
        _Pragma("unroll") for (int r = 0; r < NR; r++) acc[r] += QR::dot_raw(rh[r], sub, xr);
      } else {
        for (int r = 0; r < NR; r++)
          acc[r] += QR::dot(D0 + (ulong)r * rstride, sub, xr);
      }
    } else {
      for (int r = 0; r < NR; r++)
        acc[r] += QR::dot(D0 + (ulong)r * rstride, sub, xr);
    }
    ib += step;
    if (ib >= nb) { ib -= nb; e++; if (e < a.n_routed) D = tbl[e].d; }
  }
  q_down_epilogue<NR>(acc, row0, a.dim, y, red, rs, kk, ks, lane, false);
}

template <typename QR, int NR>
kernel void q_moe_down_t_r(device const float* h [[buffer(0)]], device float* y [[buffer(1)]],
                           constant QMoeArgs& a [[buffer(2)]], device const QDecPtr* tbl [[buffer(4)]],
                           threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                           ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = (tg * rsg + rs) * NR;
  q_moe_down_t_r_impl<QR, NR>(h, y, a, tbl, red, row0, rs, kk, ks, lane);
}

// ---------------- shared-only kernels (h_shared = h + n_routed * inter) ----------------
template <typename QS, int NR>
kernel void q_moe_gu_s(device const float* x [[buffer(0)]], device float* h_s [[buffer(1)]],
                       constant QMoeArgs& a [[buffer(2)]],
                       device const uchar* gs [[buffer(3)]], device const uchar* us [[buffer(4)]],
                       threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                       ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = (tg * rsg + rs) * NR;
  float ag[NR], au[NR];
  q_gu_rows<QS, NR>(gs, us, a.rb_gu_s, a.inter, row0, x, a.dim, kk, ks, lane, ag, au);
  q_gu_epilogue<NR>(ag, au, 1.f, row0, a.inter, h_s, red, rs, kk, ks, lane);
}

template <typename QS, int NR>
kernel void q_moe_down_s(device const float* h_s [[buffer(0)]], device float* y [[buffer(1)]],
                         constant QMoeArgs& a [[buffer(2)]], device const uchar* ds [[buffer(3)]],
                         threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                         ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = (tg * rsg + rs) * NR;
  float acc[NR];
  for (int r = 0; r < NR; r++) acc[r] = 0.f;
  constexpr ushort BPI = 32 / QS::LPB;
  const ushort sub = lane % QS::LPB, slot = lane / QS::LPB;
  const uint nb = a.inter / QS::QK;
  for (uint ib = kk * BPI + slot; ib < nb; ib += ks * BPI) {
    float4 xr[QS::X4];
    QS::load_x(h_s + ib * QS::QK, sub, xr);
    for (int r = 0; r < NR; r++)
      acc[r] += QS::dot(ds + (ulong)min(row0 + r, a.dim - 1) * a.rb_d_s + ib * QS::BB, sub, xr);
  }
  q_down_epilogue<NR>(acc, row0, a.dim, y, red, rs, kk, ks, lane, a.overwrite != 0);
}

#define Q_MOE_R_INST1(QR, name, NR)                                                                                \
  template [[host_name("q_moe_gu_r_" name "_r" #NR)]] kernel void q_moe_gu_r<QR, NR>(                              \
      device const float*, device float*, constant QMoeArgs&, device const float*, device const uchar*,            \
      device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,     \
      device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,     \
      device const uchar*, threadgroup float*, uint, ushort, ushort, ushort);                                      \
  template [[host_name("q_moe_down_r_" name "_r" #NR)]] kernel void q_moe_down_r<QR, NR>(                          \
      device const float*, device float*, constant QMoeArgs&, device const uchar*, device const uchar*,            \
      device const uchar*, device const uchar*, device const uchar*, device const uchar*, threadgroup float*,      \
      uint, ushort, ushort, ushort);                                                                               \
  template [[host_name("q_moe_gu_t_r_" name "_r" #NR)]] kernel void q_moe_gu_t_r<QR, NR>(                          \
      device const float*, device float*, constant QMoeArgs&, device const float*, device const QDecPtr*,          \
      threadgroup float*, uint, ushort, ushort, ushort);                                                           \
  template [[host_name("q_moe_down_t_r_" name "_r" #NR)]] kernel void q_moe_down_t_r<QR, NR>(                      \
      device const float*, device float*, constant QMoeArgs&, device const QDecPtr*, threadgroup float*, uint,     \
      ushort, ushort, ushort);
#define Q_MOE_R_ALL(QR, name) Q_MOE_R_INST1(QR, name, 1) Q_MOE_R_INST1(QR, name, 2) Q_MOE_R_INST1(QR, name, 4)

Q_MOE_R_ALL(QB_IQ1S, "iq1_s")
Q_MOE_R_ALL(QB_IQ1M, "iq1_m")
Q_MOE_R_ALL(QB_IQ2XXS, "iq2_xxs")
Q_MOE_R_ALL(QB_IQ2XS, "iq2_xs")
Q_MOE_R_ALL(QB_IQ2S, "iq2_s")
Q_MOE_R_ALL(QB_IQ3XXS, "iq3_xxs")
Q_MOE_R_ALL(QB_IQ3S, "iq3_s")
Q_MOE_R_ALL(QB_Q2K, "q2_k")
Q_MOE_R_ALL(QB_Q3K, "q3_k")
Q_MOE_R_ALL(QB_Q4K, "q4_k")
Q_MOE_R_ALL(QB_MXFP4, "mxfp4")
Q_MOE_R_ALL(QB_Q1_0, "q1_0")

#define Q_MOE_S_INST1(QS, name, NR)                                                                                \
  template [[host_name("q_moe_gu_s_" name "_r" #NR)]] kernel void q_moe_gu_s<QS, NR>(                              \
      device const float*, device float*, constant QMoeArgs&, device const uchar*, device const uchar*,            \
      threadgroup float*, uint, ushort, ushort, ushort);                                                           \
  template [[host_name("q_moe_down_s_" name "_r" #NR)]] kernel void q_moe_down_s<QS, NR>(                          \
      device const float*, device float*, constant QMoeArgs&, device const uchar*, threadgroup float*, uint,       \
      ushort, ushort, ushort);
#define Q_MOE_S_ALL(QS, name) Q_MOE_S_INST1(QS, name, 1) Q_MOE_S_INST1(QS, name, 2) Q_MOE_S_INST1(QS, name, 4)

Q_MOE_S_ALL(QB_Q5K, "q5_k")
Q_MOE_S_ALL(QB_Q6K, "q6_k")
Q_MOE_S_ALL(QB_Q8_0, "q8_0")
Q_MOE_S_ALL(QB_BF16, "bf16")

// ---------------- exact multi-token MoE verify kernels (n <= 8, bit-identical to n=1 decode) ----------------
struct QDecUniqueGu {
  device const uchar* g;
  device const uchar* u;
  uint n_uses;
  uint tk[8];   // (t << 4) | k  for each (token t, routed slot k) using this unique expert
  uint pad;
};

// Shared expert gate+up+SwiGLU for n <= NT tokens: 1x DRAM weight read, exact same dot/ks order as q_moe_gu_s.
// x: [n][dim], h_s: [n][inter] (contiguous shared hidden rows, stride = a.inter).
template <typename QS, int NR, int NT>
kernel void q_moe_gu_s_b(device const float* x [[buffer(0)]], device float* h_s [[buffer(1)]],
                         constant QMoeArgs& a [[buffer(2)]],
                         device const uchar* gs [[buffer(3)]], device const uchar* us [[buffer(4)]],
                         threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                         ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = (tg * rsg + rs) * NR;
  const uint n = a.pad;  // batch size n (1..NT)
  constexpr ushort BPI = 32 / QS::LPB;
  const ushort sub = lane % QS::LPB, slot = lane / QS::LPB;
  const uint nb = a.dim / QS::QK;
  float ag[NR][NT], au[NR][NT];
  _Pragma("unroll") for (int r = 0; r < NR; r++) _Pragma("unroll") for (int t = 0; t < NT; t++) { ag[r][t] = 0.f; au[r][t] = 0.f; }
  ulong roff[NR];
  _Pragma("unroll") for (int r = 0; r < NR; r++) roff[r] = (ulong)min(row0 + r, a.inter - 1) * a.rb_gu_s;
  for (uint ib = kk * BPI + slot; ib < nb; ib += ks * BPI) {
    const ulong boff = (ulong)ib * QS::BB;
    if constexpr (QS::EXACT_DOT_B) {
      _Pragma("unroll") for (int r = 0; r < NR; r++) {
        typename QS::Block ug = QS::unpack(gs + roff[r] + boff, sub);
        typename QS::Block uu = QS::unpack(us + roff[r] + boff, sub);
        _Pragma("unroll") for (int t = 0; t < NT; t++) {
          if (uint(t) < n) {
            float4 xr[QS::X4];
            QS::load_x(x + (ulong)t * a.dim + ib * QS::QK, sub, xr);
            ag[r][t] = QS::dot_b(ug, xr, ag[r][t]);
            au[r][t] = QS::dot_b(uu, xr, au[r][t]);
          }
        }
      }
    } else {
      _Pragma("unroll") for (int t = 0; t < NT; t++) {
        if (uint(t) < n) {
          float4 xr[QS::X4];
          QS::load_x(x + (ulong)t * a.dim + ib * QS::QK, sub, xr);
          _Pragma("unroll") for (int r = 0; r < NR; r++) {
            ag[r][t] += QS::dot(gs + roff[r] + boff, sub, xr);
            au[r][t] += QS::dot(us + roff[r] + boff, sub, xr);
          }
        }
      }
    }
  }
  _Pragma("unroll") for (int t = 0; t < NT; t++)
    if (uint(t) < n)
      _Pragma("unroll") for (int r = 0; r < NR; r++) { ag[r][t] = simd_sum(ag[r][t]); au[r][t] = simd_sum(au[r][t]); }
  if (ks > 1) {
    if (lane == 0)
      _Pragma("unroll") for (int t = 0; t < NT; t++)
        if (uint(t) < n)
          _Pragma("unroll") for (int r = 0; r < NR; r++) {
            const uint idx = (((t * rsg + rs) * NR + r) * 2) * ks + kk;
            red[idx] = ag[r][t]; red[idx + ks] = au[r][t];
          }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk != 0) return;
    _Pragma("unroll") for (int t = 0; t < NT; t++)
      if (uint(t) < n)
        _Pragma("unroll") for (int r = 0; r < NR; r++) {
          const uint idx = (((t * rsg + rs) * NR + r) * 2) * ks;
          float sgv = 0, suv = 0;
          for (ushort k = 0; k < ks; k++) { sgv += red[idx + k]; suv += red[idx + ks + k]; }
          ag[r][t] = sgv; au[r][t] = suv;
        }
  }
  if (lane == 0)
    _Pragma("unroll") for (int t = 0; t < NT; t++) {
      if (uint(t) < n) {
        _Pragma("unroll") for (int r = 0; r < NR; r++) {
          const uint row = row0 + r;
          if (row < a.inter) h_s[(ulong)t * a.inter + row] = q_swiglu(ag[r][t], au[r][t], 1.f);
        }
      }
    }
}

// Shared expert down for n <= NT tokens: 1x DRAM weight read, exact same dot/ks order as q_moe_down_s.
template <typename QS, int NR, int NT>
kernel void q_moe_down_s_b(device const float* h_s [[buffer(0)]], device float* y [[buffer(1)]],
                           constant QMoeArgs& a [[buffer(2)]], device const uchar* ds [[buffer(3)]],
                           threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                           ushort nsg [[simdgroups_per_threadgroup]]) {
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = (tg * rsg + rs) * NR;
  const uint n = a.pad;
  constexpr ushort BPI = 32 / QS::LPB;
  const ushort sub = lane % QS::LPB, slot = lane / QS::LPB;
  const uint nb = a.inter / QS::QK;
  float acc[NR][NT];
  _Pragma("unroll") for (int r = 0; r < NR; r++) _Pragma("unroll") for (int t = 0; t < NT; t++) acc[r][t] = 0.f;
  ulong roff[NR];
  _Pragma("unroll") for (int r = 0; r < NR; r++) roff[r] = (ulong)min(row0 + r, a.dim - 1) * a.rb_d_s;
  for (uint ib = kk * BPI + slot; ib < nb; ib += ks * BPI) {
    const ulong boff = (ulong)ib * QS::BB;
    if constexpr (QS::EXACT_DOT_B) {
      typename QS::Block ud[NR];
      _Pragma("unroll") for (int r = 0; r < NR; r++) ud[r] = QS::unpack(ds + roff[r] + boff, sub);
      _Pragma("unroll") for (int t = 0; t < NT; t++) {
        if (uint(t) < n) {
          float4 xr[QS::X4];
          QS::load_x(h_s + (ulong)t * a.inter + ib * QS::QK, sub, xr);
          _Pragma("unroll") for (int r = 0; r < NR; r++) acc[r][t] = QS::dot_b(ud[r], xr, acc[r][t]);
        }
      }
    } else {
      _Pragma("unroll") for (int t = 0; t < NT; t++) {
        if (uint(t) < n) {
          float4 xr[QS::X4];
          QS::load_x(h_s + (ulong)t * a.inter + ib * QS::QK, sub, xr);
          _Pragma("unroll") for (int r = 0; r < NR; r++) acc[r][t] += QS::dot(ds + roff[r] + boff, sub, xr);
        }
      }
    }
  }
  _Pragma("unroll") for (int t = 0; t < NT; t++)
    if (uint(t) < n)
      _Pragma("unroll") for (int r = 0; r < NR; r++) acc[r][t] = simd_sum(acc[r][t]);
  if (ks > 1) {
    if (lane == 0)
      _Pragma("unroll") for (int t = 0; t < NT; t++)
        if (uint(t) < n)
          _Pragma("unroll") for (int r = 0; r < NR; r++) red[((t * rsg + rs) * NR + r) * ks + kk] = acc[r][t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk != 0) return;
    _Pragma("unroll") for (int t = 0; t < NT; t++)
      if (uint(t) < n)
        _Pragma("unroll") for (int r = 0; r < NR; r++) {
          float s = 0;
          for (ushort k = 0; k < ks; k++) s += red[((t * rsg + rs) * NR + r) * ks + k];
          acc[r][t] = s;
        }
  }
  if (lane == 0) {
    const bool ov = a.overwrite != 0;
    _Pragma("unroll") for (int t = 0; t < NT; t++) {
      if (uint(t) < n) {
        _Pragma("unroll") for (int r = 0; r < NR; r++) {
          const uint row = row0 + r;
          if (row < a.dim) {
            device float* yp = y + (ulong)t * a.dim + row;
            if (ov) *yp = acc[r][t];
            else *yp += acc[r][t];
          }
        }
      }
    }
  }
}

// Batched 2D-grid routed gate+up+SwiGLU: grid = (n, tiles * n_routed, 1), tg.x = token t (L2 row-tile sharing).
template <typename QR, int NR>
kernel void q_moe_gu_t_r_2d(device const float* x [[buffer(0)]], device float* h [[buffer(1)]],
                            constant QMoeArgs& a [[buffer(2)]], device const float* wts [[buffer(3)]],
                            device const QDecPtr* tbl [[buffer(4)]],
                            threadgroup float* red [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                            ushort nsg [[simdgroups_per_threadgroup]]) {
  const uint t = tg.x;
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint e = tg.y / a.tiles;
  const uint row0 = ((tg.y % a.tiles) * rsg + rs) * NR;
  const uint tk_flat = t * a.n_routed + e;
  device const QDecPtr* tblt = tbl + (ulong)t * a.n_routed;
  float ag[NR], au[NR];
  q_gu_rows<QR, NR>(tblt[e].g, tblt[e].u, a.rb_gu_r, a.inter, row0, x + (ulong)t * a.dim, a.dim, kk, ks, lane, ag, au);
  q_gu_epilogue<NR>(ag, au, wts[tk_flat], row0, a.inter, h + (ulong)tk_flat * a.inter, red, rs, kk, ks, lane);
}

// Split unique-expert deduplicated routed gate+up+SwiGLU:
//   u1  (NR=2, rsg=4): low-reg fast path for nu==1 experts (identical codegen/occupancy to n=1 q_moe_gu_t_r)
//   uM  (NR=1, rsg=8, MT=4): low-reg dedup path for nu>=2 shared experts (nu 2..4 when MACSEEK_MOE_GU_UM8=1)
//   uM8 (NR=1, rsg=8, MT=8): single-pass dedup path for nu 5..8 shared experts (n>=5 with MACSEEK_MOE_GU_UM8=1)
// All write disjoint (t, k) rows of h and run concurrently with zero barrier between them.
template <typename QR, int NR>
kernel void q_moe_gu_t_r_u1(device const float* x [[buffer(0)]], device float* h [[buffer(1)]],
                            constant QMoeArgs& a [[buffer(2)]], device const float* wts [[buffer(3)]],
                            device const QDecUniqueGu* utbl [[buffer(4)]],
                            threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                            ushort nsg [[simdgroups_per_threadgroup]]) {
  const uint u = tg / a.tiles;
  if (utbl[u].n_uses != 1u) return;
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = ((tg % a.tiles) * rsg + rs) * NR;
  const uint pk = utbl[u].tk[0];
  const uint t = pk >> 4, k = pk & 15u;
  const uint tk_flat = t * a.n_routed + k;
  float ag[NR], au[NR];
  q_gu_rows<QR, NR>(utbl[u].g, utbl[u].u, a.rb_gu_r, a.inter, row0, x + (ulong)t * a.dim, a.dim, kk, ks, lane, ag, au);
  q_gu_epilogue<NR>(ag, au, wts[tk_flat], row0, a.inter, h + (ulong)tk_flat * a.inter, red, rs, kk, ks, lane);
}

// Specialized branchless nu==2 dedup path (NR=2, rsg=4 -> 8 rows/TG, 2x fewer x loads, same 8 acc regs as uM!).
template <typename QR, int NR>
kernel void q_moe_gu_t_r_u2(device const float* x [[buffer(0)]], device float* h [[buffer(1)]],
                            constant QMoeArgs& a [[buffer(2)]], device const float* wts [[buffer(3)]],
                            device const QDecUniqueGu* utbl [[buffer(4)]],
                            threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                            ushort nsg [[simdgroups_per_threadgroup]]) {
  const uint u = tg / a.tiles;
  if (utbl[u].n_uses != 2u) return;
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = ((tg % a.tiles) * rsg + rs) * NR;
  device const uchar* g = utbl[u].g;
  device const uchar* up = utbl[u].u;
  constexpr ushort BPI = 32 / QR::LPB;
  const ushort sub = lane % QR::LPB, slot = lane / QR::LPB;
  const uint nb = a.dim / QR::QK;
  const uint pk0 = utbl[u].tk[0], pk1 = utbl[u].tk[1];
  const uint t0 = pk0 >> 4, tk0 = t0 * a.n_routed + (pk0 & 15u);
  const uint t1 = pk1 >> 4, tk1 = t1 * a.n_routed + (pk1 & 15u);
  device const float* x0 = x + (ulong)t0 * a.dim;
  device const float* x1 = x + (ulong)t1 * a.dim;
  ulong roff[NR];
  _Pragma("unroll") for (int r = 0; r < NR; r++) roff[r] = (ulong)min(row0 + r, a.inter - 1) * a.rb_gu_r;
  float ag0[NR], au0[NR], ag1[NR], au1[NR];
  _Pragma("unroll") for (int r = 0; r < NR; r++) { ag0[r] = 0.f; au0[r] = 0.f; ag1[r] = 0.f; au1[r] = 0.f; }
  for (uint ib = kk * BPI + slot; ib < nb; ib += ks * BPI) {
    const ulong boff = (ulong)ib * QR::BB;
    float4 xr0[QR::X4], xr1[QR::X4];
    QR::load_x(x0 + ib * QR::QK, sub, xr0);
    QR::load_x(x1 + ib * QR::QK, sub, xr1);
    #pragma clang loop unroll(disable)
    for (int r = 0; r < NR; r++) {
      const typename QR::Block ugr = QR::unpack(g + roff[r] + boff, sub);
      ag0[r] = QR::dot_b(ugr, xr0, ag0[r]);
      ag1[r] = QR::dot_b(ugr, xr1, ag1[r]);
      const typename QR::Block uur = QR::unpack(up + roff[r] + boff, sub);
      au0[r] = QR::dot_b(uur, xr0, au0[r]);
      au1[r] = QR::dot_b(uur, xr1, au1[r]);
    }
  }
  _Pragma("unroll") for (int r = 0; r < NR; r++) {
    ag0[r] = simd_sum(ag0[r]); au0[r] = simd_sum(au0[r]);
    ag1[r] = simd_sum(ag1[r]); au1[r] = simd_sum(au1[r]);
  }
  q_gu_epilogue<NR>(ag0, au0, wts[tk0], row0, a.inter, h + (ulong)tk0 * a.inter, red, rs, kk, ks, lane);
  if (ks > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
  q_gu_epilogue<NR>(ag1, au1, wts[tk1], row0, a.inter, h + (ulong)tk1 * a.inter, red, rs, kk, ks, lane);
}

template <typename QR, int NR, int MT = 4>
kernel void q_moe_gu_t_r_uM(device const float* x [[buffer(0)]], device float* h [[buffer(1)]],
                            constant QMoeArgs& a [[buffer(2)]], device const float* wts [[buffer(3)]],
                            device const QDecUniqueGu* utbl [[buffer(4)]],
                            threadgroup float* red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                            ushort nsg [[simdgroups_per_threadgroup]]) {
  const uint u = tg / a.tiles;
  const uint nu = utbl[u].n_uses;
  if (nu < 2u) return;
  if ((a.gu_filter == 1u && nu > 4u) || (a.gu_filter == 2u && nu < 5u)) return;
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = ((tg % a.tiles) * rsg + rs) * NR;
  device const uchar* g = utbl[u].g;
  device const uchar* up = utbl[u].u;
  constexpr ushort BPI = 32 / QR::LPB;
  const ushort sub = lane % QR::LPB, slot = lane / QR::LPB;
  const uint nb = a.dim / QR::QK;
  ulong roff[NR];
  _Pragma("unroll") for (int r = 0; r < NR; r++) roff[r] = (ulong)min(row0 + r, a.inter - 1) * a.rb_gu_r;

  for (uint m0 = 0; m0 < nu; m0 += MT) {
    const uint rem = min((uint)MT, nu - m0);
    uint tks[MT], toks[MT];
    _Pragma("unroll") for (uint j = 0; j < MT; j++) {
      uint pk = j < rem ? utbl[u].tk[m0 + j] : 0u;
      toks[j] = pk >> 4;
      tks[j] = (pk >> 4) * a.n_routed + (pk & 15u);
    }
    float ag[NR][MT], au[NR][MT];
    _Pragma("unroll") for (int r = 0; r < NR; r++)
      _Pragma("unroll") for (uint j = 0; j < MT; j++) { ag[r][j] = 0.f; au[r][j] = 0.f; }
    for (uint ib = kk * BPI + slot; ib < nb; ib += ks * BPI) {
      const ulong boff = (ulong)ib * QR::BB;
      typename QR::Block ug[NR], uu[NR];
      _Pragma("unroll") for (int r = 0; r < NR; r++) {
        ug[r] = QR::unpack(g + roff[r] + boff, sub);
        uu[r] = QR::unpack(up + roff[r] + boff, sub);
      }
      _Pragma("unroll") for (uint j = 0; j < MT; j++) {
        if (j < rem) {
          float4 xr[QR::X4];
          QR::load_x(x + (ulong)toks[j] * a.dim + ib * QR::QK, sub, xr);
          _Pragma("unroll") for (int r = 0; r < NR; r++) {
            ag[r][j] = QR::dot_b(ug[r], xr, ag[r][j]);
            au[r][j] = QR::dot_b(uu[r], xr, au[r][j]);
          }
        }
      }
    }
    _Pragma("unroll") for (uint j = 0; j < MT; j++) {
      if (j < rem) {
        float gj[NR], uj[NR];
        _Pragma("unroll") for (int r = 0; r < NR; r++) { gj[r] = simd_sum(ag[r][j]); uj[r] = simd_sum(au[r][j]); }
        q_gu_epilogue<NR>(gj, uj, wts[tks[j]], row0, a.inter, h + (ulong)tks[j] * a.inter, red, rs, kk, ks, lane);
        if (ks > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

// Batched 2D-grid routed down: grid = (n, tiles, 1), tg.x = token t so all n tokens hit the same rows hot in L2!
template <typename QR, int NR>
kernel void q_moe_down_t_r_b(device const float* h [[buffer(0)]], device float* y [[buffer(1)]],
                             constant QMoeArgs& a [[buffer(2)]], device const QDecPtr* tbl [[buffer(4)]],
                             threadgroup float* red [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                             ushort nsg [[simdgroups_per_threadgroup]]) {
  const uint t = tg.x;
  const ushort ks = a.ksplit, kk = sg % ks, rs = sg / ks, rsg = nsg / ks;
  const uint row0 = (tg.y * rsg + rs) * NR;
  device const float* ht = h + (ulong)t * a.n_routed * a.inter;
  device float* yt = y + (ulong)t * a.dim;
  device const QDecPtr* tblt = tbl + (ulong)t * a.n_routed;
  q_moe_down_t_r_impl<QR, NR>(ht, yt, a, tblt, red, row0, rs, kk, ks, lane);
}

#define Q_MOE_SB_INST1(QS, name, NR, NT)                                                                           \
  template [[host_name("q_moe_gu_s_b_" name "_r" #NR "_n" #NT)]] kernel void q_moe_gu_s_b<QS, NR, NT>(             \
      device const float*, device float*, constant QMoeArgs&, device const uchar*, device const uchar*,            \
      threadgroup float*, uint, ushort, ushort, ushort);                                                           \
  template [[host_name("q_moe_down_s_b_" name "_r" #NR "_n" #NT)]] kernel void q_moe_down_s_b<QS, NR, NT>(         \
      device const float*, device float*, constant QMoeArgs&, device const uchar*, threadgroup float*, uint,       \
      ushort, ushort, ushort);
#define Q_MOE_SB_ALL(QS, name) \
  Q_MOE_SB_INST1(QS, name, 1, 2) Q_MOE_SB_INST1(QS, name, 2, 2) \
  Q_MOE_SB_INST1(QS, name, 1, 4) Q_MOE_SB_INST1(QS, name, 2, 4) \
  Q_MOE_SB_INST1(QS, name, 1, 6) Q_MOE_SB_INST1(QS, name, 2, 6) \
  Q_MOE_SB_INST1(QS, name, 1, 8)

Q_MOE_SB_ALL(QB_Q5K, "q5_k")
Q_MOE_SB_ALL(QB_Q6K, "q6_k")
Q_MOE_SB_ALL(QB_Q8_0, "q8_0")
Q_MOE_SB_ALL(QB_BF16, "bf16")

#define Q_MOE_RB_ALL(QR, name)                                                                                     \
  template [[host_name("q_moe_gu_t_r_2d_" name "_r2")]] kernel void q_moe_gu_t_r_2d<QR, 2>(                        \
      device const float*, device float*, constant QMoeArgs&, device const float*, device const QDecPtr*,          \
      threadgroup float*, uint2, ushort, ushort, ushort);                                                          \
  template [[host_name("q_moe_gu_t_r_u1_" name "_r2")]] kernel void q_moe_gu_t_r_u1<QR, 2>(                        \
      device const float*, device float*, constant QMoeArgs&, device const float*, device const QDecUniqueGu*,     \
      threadgroup float*, uint, ushort, ushort, ushort);                                                           \
  template [[host_name("q_moe_gu_t_r_u2_" name "_r2")]] kernel void q_moe_gu_t_r_u2<QR, 2>(                        \
      device const float*, device float*, constant QMoeArgs&, device const float*, device const QDecUniqueGu*,     \
      threadgroup float*, uint, ushort, ushort, ushort);                                                           \
  template [[host_name("q_moe_gu_t_r_u2_" name "_r1")]] kernel void q_moe_gu_t_r_u2<QR, 1>(                        \
      device const float*, device float*, constant QMoeArgs&, device const float*, device const QDecUniqueGu*,     \
      threadgroup float*, uint, ushort, ushort, ushort);                                                           \
  template [[host_name("q_moe_gu_t_r_uM_" name "_r1")]] kernel void q_moe_gu_t_r_uM<QR, 1, 4>(                     \
      device const float*, device float*, constant QMoeArgs&, device const float*, device const QDecUniqueGu*,     \
      threadgroup float*, uint, ushort, ushort, ushort);                                                           \
  template [[host_name("q_moe_gu_t_r_uM8_" name "_r1")]] kernel void q_moe_gu_t_r_uM<QR, 1, 8>(                    \
      device const float*, device float*, constant QMoeArgs&, device const float*, device const QDecUniqueGu*,     \
      threadgroup float*, uint, ushort, ushort, ushort);                                                           \
  template [[host_name("q_moe_down_t_r_b_" name "_r2")]] kernel void q_moe_down_t_r_b<QR, 2>(                      \
      device const float*, device float*, constant QMoeArgs&, device const QDecPtr*, threadgroup float*, uint2,    \
      ushort, ushort, ushort);                                                                                     \
  template [[host_name("q_moe_down_t_r_b_" name "_r4")]] kernel void q_moe_down_t_r_b<QR, 4>(                      \
      device const float*, device float*, constant QMoeArgs&, device const QDecPtr*, threadgroup float*, uint2,    \
      ushort, ushort, ushort);

Q_MOE_RB_ALL(QB_IQ1S, "iq1_s")
Q_MOE_RB_ALL(QB_IQ1M, "iq1_m")
Q_MOE_RB_ALL(QB_IQ2XXS, "iq2_xxs")
Q_MOE_RB_ALL(QB_IQ2XS, "iq2_xs")
Q_MOE_RB_ALL(QB_IQ2S, "iq2_s")
Q_MOE_RB_ALL(QB_IQ3XXS, "iq3_xxs")
Q_MOE_RB_ALL(QB_IQ3S, "iq3_s")
Q_MOE_RB_ALL(QB_Q2K, "q2_k")
Q_MOE_RB_ALL(QB_Q3K, "q3_k")
Q_MOE_RB_ALL(QB_Q4K, "q4_k")
Q_MOE_RB_ALL(QB_MXFP4, "mxfp4")
Q_MOE_RB_ALL(QB_Q1_0, "q1_0")
