// MoE prefill: grouped GEMM over experts with the tensor API.
//   q_moe_gather : Xg[i] = half(X[tok[i]]) for the expert-sorted entries, then Xg[total + t] = half(X[t]) (shared)
//   q_moe_mm_gu  : per (expert, token tile, row tile): G = Xg_e . Wg^T, U = Xg_e . Wu^T  (two dequant tiles, two
//                  accumulators) -> H[i][r] = half(silu(min(G,10)) * clamp(U,-10,10) * wt[i])
//   q_moe_mm_down: Z[i] = H_e[i] . Wd^T  (F32)
//   q_moe_reduce : Y[t] += Z[total + t] + sum_k Z[slot_of[t][k]]   (deterministic order)
// Expert weights are reached through a device pointer table (gpuAddress + offset, written by the host into the
// scratch header); tiles map to experts through a host-written tile table.
#include "quant_tile.h"

struct QExpPtr { device const uchar* g; device const uchar* u; device const uchar* d; };

struct QMoePArgs {
  uint n;           // tokens
  uint total;       // routed entries (sum of expert token counts)
  uint dim;         // 5120
  uint inter;       // 2304
  uint rb_gu, rb_d; // row bytes of this dispatch's gate/up and down types
  uint k_per_token; // slot_of row length
};

kernel void q_moe_gather(device const float* X [[buffer(0)]], device half* Xg [[buffer(1)]],
                         device const int* tok [[buffer(2)]], constant QMoePArgs& a [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.y, c4 = gid.x;
  if (i >= a.total + a.n || c4 >= a.dim / 4) return;
  const uint src = i < a.total ? (uint)tok[i] : i - a.total;
  ((device half4*)(Xg + (ulong)i * a.dim))[c4] = half4(((device const float4*)(X + (ulong)src * a.dim))[c4]);
}

// tile table entry: x = expert index (into ptrs / offs), y = first token row of the tile within the expert
template <typename Q, int TM, int TN, int NSG>
kernel void q_moe_mm_gu(device const half* Xg [[buffer(0)]], device half* H [[buffer(1)]],
                        constant QMoePArgs& a [[buffer(2)]], device const float* wt [[buffer(3)]],
                        device const QExpPtr* ptrs [[buffer(4)]], device const uint* offs [[buffer(5)]],
                        device const uint2* tiles [[buffer(6)]], threadgroup half* tw [[threadgroup(0)]],
                        uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
  constexpr int TK = 128;
  const uint2 te = tiles[tg.y];
  const uint e = te.x, base = offs[e] + te.y, m = offs[e + 1] - base;
  const uint r0 = tg.x * TN;
  device const uchar* Wg = ptrs[e].g;
  device const uchar* Wu = ptrs[e].u;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)(Xg + (ulong)base * a.dim),
                                                              dextents<int32_t, 2>(a.dim, min(m, (uint)TM)));
  constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  threadgroup half* tg_g = tw;
  threadgroup half* tg_u = tw + TN * TK;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tG(tg_g, dextents<int32_t, 2>(TK, TN));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tU(tg_u, dextents<int32_t, 2>(TK, TN));
  auto cG = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tG), float>();
  auto cU = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tU), float>();
  for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0; cU[i] = 0; }
  for (uint k0 = 0; k0 < a.dim; k0 += TK) {
    q_tile_deq<Q, TN, TK, 32 * NSG>(Wg, a.rb_gu, a.inter, r0, k0, tg_g, tid);
    q_tile_deq<Q, TN, TK, 32 * NSG>(Wu, a.rb_gu, a.inter, r0, k0, tg_u, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto xs = tX.slice(k0, 0);
    op.run(xs, tG, cG);
    op.run(xs, tU, cU);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
    if (!cG.is_valid_element(i)) continue;
    auto idx = cG.get_multidimensional_index(i);  // [0] = weight row within tile, [1] = token within tile
    const uint r = r0 + idx[0], t = idx[1];
    if (r >= a.inter || t >= m) continue;
    float g = min(cG[i], 10.f), u = clamp(cU[i], -10.f, 10.f);
    const float w = base + t < a.total ? wt[base + t] : 1.f;
    H[(ulong)(base + t) * a.inter + r] = half(g / (1.f + exp(-g)) * u * w);
  }
}

template <typename Q, int TM, int TN, int NSG>
kernel void q_moe_mm_down(device const half* H [[buffer(0)]], device float* Z [[buffer(1)]],
                          constant QMoePArgs& a [[buffer(2)]], device const QExpPtr* ptrs [[buffer(4)]],
                          device const uint* offs [[buffer(5)]], device const uint2* tiles [[buffer(6)]],
                          threadgroup half* tw [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]]) {
  constexpr int TK = 128;
  const uint2 te = tiles[tg.y];
  const uint e = te.x, base = offs[e] + te.y, m = min(offs[e + 1] - base, (uint)TM);
  const uint r0 = tg.x * TN;
  device const uchar* Wd = ptrs[e].d;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)(H + (ulong)base * a.inter),
                                                              dextents<int32_t, 2>(a.inter, m));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tZ(Z + (ulong)base * a.dim, dextents<int32_t, 2>(a.dim, m));
  constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW0(tw, dextents<int32_t, 2>(TK, TN));
  auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW0), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;
  uint it = 0;
  for (uint k0 = 0; k0 < a.inter; k0 += TK, it++) {
    threadgroup half* tile = tw + (it & 1) * (TN * TK);
    q_tile_deq<Q, TN, TK, 32 * NSG>(Wd, a.rb_d, a.dim, r0, k0, tile, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(tile, dextents<int32_t, 2>(TK, TN));
    auto xs = tX.slice(k0, 0);
    op.run(xs, tW, cT);
  }
  auto zs = tZ.slice(r0, 0);
  cT.store(zs);
}

// ---- per-simdgroup register path: every simdgroup dequantizes its own weight sub-tile straight into the matmul's
// right-input cooperative tensor (no threadgroup memory, no barriers), so the ALU dequant of some simdgroups overlaps
// the tensor-unit work of others. The cooperative layout holds runs of 4 consecutive K elements of one weight row
// (verified by tests), dequantized with Q::deq4.
// Lane layout of the right-input cooperative tensor of matmul2d<(TM, TN, TK, transpose_right), execution_simdgroup>
// (dumped on M5, checked by test_quant_moe_prefill): lane L owns K quad q = (L&1) | ((L>>3)&1)<<1 and row
// rr = ((L>>1)&3) | ((L>>4)&1)<<2; element i = 4*(RB*g + rb) + c holds k = 16g + 4q + c, row = rr + 8rb (RB = TN/8).
// q_deqq<Q, NG>: the NG quads k = k0 + 16g + 4q (g < NG) of one weight row as half4.
// grid tables used by the cooperative dequant (device copies of the constant tables: divergent per-lane lookups are
// much cheaper through the regular load path than through constant memory)
struct QMoeTbl { device const uint2* g1; threadgroup const uint2* g2; };
// tables: tbl = device copy (IQ1_S half grid 4096 uint2 | IQ2_XXS half grid 512 uint2 | IQ2_XS half grid 1024 uint2 |
// IQ2_S half grid 2048 uint2 | IQ3_XXS half grid 256 uint2 | IQ3_S half grid 512 uint2).
// IQ2_XXS (4 KB), IQ2_XS (8 KB), IQ3_XXS (2 KB), and IQ3_S (4 KB) copy into TG memory; IQ1_S (32 KB) and IQ2_S (16 KB)
// read directly from device memory (keeps TG memory at 16 B -> full occupancy).
template <typename Q, int NSG>
static inline QMoeTbl q_moe_tbl(device const uint2* tbl, threadgroup uint2* tgt, ushort sg, ushort lane) {
  if (is_same<Q, QB_IQ2XXS>::value) {
    for (uint i = sg * 32 + lane; i < 512; i += 32 * NSG) tgt[i] = tbl[4096 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (is_same<Q, QB_IQ2XS>::value) {
    for (uint i = sg * 32 + lane; i < 1024; i += 32 * NSG) tgt[i] = tbl[4608 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (is_same<Q, QB_IQ3XXS>::value) {
    for (uint i = sg * 32 + lane; i < 256; i += 32 * NSG) tgt[i] = tbl[7680 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (is_same<Q, QB_IQ3S>::value) {
    for (uint i = sg * 32 + lane; i < 512; i += 32 * NSG) tgt[i] = tbl[7936 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return QMoeTbl{tbl, tgt};
}
template <typename Q, int NG> struct QDeqq {
  static inline void run(device const uchar* row, uint k0, uint q, thread half4* out, thread const QMoeTbl& tb) {
    for (int g = 0; g < NG; g++) {
      const uint k = k0 + 16 * g + 4 * q;
      out[g] = half4(Q::deq4(row + (ulong)(k / Q::QK) * Q::BB, k % Q::QK));
    }
  }
};
template <int NG> struct QDeqq<QB_IQ1S, NG> {  // two quads per 32-element sub-block share d / qh / qs
  static inline void run(device const uchar* row, uint k0, uint q, thread half4* out, thread const QMoeTbl& tb) {
    for (int g2 = 0; g2 < NG; g2 += 2) {
      const uint k = k0 + 16 * g2;
      device const uchar* b = row + (ulong)(k >> 8) * 50;
      const uint ib = (k >> 5) & 7;
      const uint qh = q_ld16(b + 34 + 2 * ib), qs = q_ld32(b + 2 + 4 * ib);
      const float dl = q_ldh(b) * float(2 * ((qh >> 12) & 7) + 1), delta = (qh & 0x8000) ? -0.125f : 0.125f;
      for (int h = 0; h < 2 && g2 + h < NG; h++) {
        const uint gq = 2 * h + (q >> 1);
        const uint2 e = tb.g1[2 * (((qs >> (8 * gq)) & 0xFF) | (((qh >> (3 * gq)) & 7) << 8)) + (q & 1)];
        out[g2 + h] = half4(dl * (float4(as_type<half4>(e)) + delta));
      }
    }
  }
};
template <int NG> struct QDeqq<QB_IQ1M, NG> {
  static inline void run(device const uchar* row, uint k0, uint q, thread half4* out, thread const QMoeTbl& tb) {
    for (int g2 = 0; g2 < NG; g2 += 2) {
      const uint k = k0 + 16 * g2;
      device const uchar* b = row + (ulong)(k >> 8) * 56;
      const uint ib = (k >> 5) & 7;
      const uint sc01 = q_ld32(b + 48), sc23 = q_ld32(b + 52);
      const float d = QB_IQ1M::block_d(b, sc01, sc23);
      const uint swp = ((ib < 4 ? sc01 : sc23) >> (16 * ((ib >> 1) & 1))) >> (6 * (ib & 1));
      const float dl0 = d * float(2 * (swp & 7u) + 1), dl1 = d * float(2 * ((swp >> 3) & 7u) + 1);
      const uint qs = q_ld32(b + 4 * ib), qh16 = q_ld16(b + 32 + 2 * ib);
      for (int h = 0; h < 2 && g2 + h < NG; h++) {
        const uint gq = 2 * h + (q >> 1);
        const uint nib = (qh16 >> (4 * gq)) & 0xFu;
        const float delta = (nib & 8u) ? -0.125f : 0.125f;
        const uint2 e = tb.g1[2 * (((qs >> (8 * gq)) & 0xFFu) | ((nib & 7u) << 8)) + (q & 1)];
        out[g2 + h] = half4((h == 0 ? dl0 : dl1) * (float4(as_type<half4>(e)) + delta));
      }
    }
  }
};
template <int NG> struct QDeqq<QB_IQ2XXS, NG> {
  static inline void run(device const uchar* row, uint k0, uint q, thread half4* out, thread const QMoeTbl& tb) {
    for (int g2 = 0; g2 < NG; g2 += 2) {
      const uint k = k0 + 16 * g2;
      device const uchar* b = row + (ulong)(k >> 8) * 66;
      const uint ib = (k >> 5) & 7;
      const uint idx = q_ld32(b + 2 + 8 * ib), a1 = q_ld32(b + 6 + 8 * ib);
      const float db = q_ldh(b) * (0.5f + float(a1 >> 28)) * 0.25f;
      for (int h = 0; h < 2 && g2 + h < NG; h++) {
        const uint gq = 2 * h + (q >> 1);
        // 7 sign bits + parity -> half sign-bit masks (ALU beats a second table lookup)
        const uint s7 = (a1 >> (7 * gq)) & 127;
        const uint sb = ((s7 | ((popcount(s7) & 1u) << 7)) >> (4 * (q & 1))) & 15u;
        const uint2 sm = uint2(((sb & 1u) << 15) | ((sb & 2u) << 30), ((sb & 4u) << 13) | ((sb & 8u) << 28));
        const uint2 e = tb.g2[2 * ((idx >> (8 * gq)) & 0xFFu) + (q & 1)] ^ sm;  // threadgroup copy of the grid
        out[g2 + h] = half4(db * float4(as_type<half4>(e)));
      }
    }
  }
};
template <int NG> struct QDeqq<QB_IQ2XS, NG> {
  static inline void run(device const uchar* row, uint k0, uint q, thread half4* out, thread const QMoeTbl& tb) {
    for (int g2 = 0; g2 < NG; g2 += 2) {
      const uint k = k0 + 16 * g2;
      device const uchar* b = row + (ulong)(k >> 8) * 74;
      const uint ib = (k >> 5) & 7;
      const float d = q_ldh(b);
      const uint sc = b[66 + ib];
      const float db0 = d * (0.5f + float(sc & 0xFu)) * 0.25f, db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
      for (int h = 0; h < 2 && g2 + h < NG; h++) {
        const uint gq = 2 * h + (q >> 1);
        const uint w = q_ld16(b + 2 + 8 * ib + 2 * gq);
        const uint s7 = w >> 9;
        const uint sb = ((s7 | ((popcount(s7) & 1u) << 7)) >> (4 * (q & 1))) & 15u;
        const uint2 sm = uint2(((sb & 1u) << 15) | ((sb & 2u) << 30), ((sb & 4u) << 13) | ((sb & 8u) << 28));
        const uint2 e = tb.g2[2 * (w & 511u) + (q & 1)] ^ sm;
        out[g2 + h] = half4((h == 0 ? db0 : db1) * float4(as_type<half4>(e)));
      }
    }
  }
};

template <int NG> struct QDeqq<QB_IQ2S, NG> {
  static inline void run(device const uchar* row, uint k0, uint q, thread half4* out, thread const QMoeTbl& tb) {
    device const uint2* g2s = tb.g1 + 5632;
    for (int g2 = 0; g2 < NG; g2 += 2) {
      const uint k = k0 + 16 * g2;
      device const uchar* b = row + (ulong)(k >> 8) * 82;
      const uint ib = (k >> 5) & 7;
      const float d = q_ldh(b);
      const uint sc = b[74 + ib];
      const float db0 = d * (0.5f + float(sc & 0xFu)) * 0.25f, db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
      const uint qs4 = q_ld32(b + 2 + 4 * ib);
      const uint sg4 = q_ld32(b + 34 + 4 * ib);
      const uint qh = b[66 + ib];
      for (int h = 0; h < 2 && g2 + h < NG; h++) {
        const uint gq = 2 * h + (q >> 1);
        const uint idx = ((qs4 >> (8 * gq)) & 0xFFu) | (((qh >> (2 * gq)) & 3u) << 8);
        const ushort sb = ushort((sg4 >> (8 * gq + 4 * (q & 1))) & 15u);
        const uint2 e = g2s[2 * idx + (q & 1)];
        const half4 hv = as_type<half4>(as_type<ushort4>(e) ^ ((ushort4(sb) << ushort4(15, 14, 13, 12)) & ushort4(0x8000u)));
        out[g2 + h] = half4((h == 0 ? db0 : db1) * float4(hv));
      }
    }
  }
};

template <int NG> struct QDeqq<QB_IQ3XXS, NG> {
  static inline void run(device const uchar* row, uint k0, uint q, thread half4* out, thread const QMoeTbl& tb) {
    for (int g2 = 0; g2 < NG; g2 += 2) {
      const uint k = k0 + 16 * g2;
      device const uchar* b = row + (ulong)(k >> 8) * 98;
      const uint ib = (k >> 5) & 7;
      const uint aux = q_ld32(b + 66 + 4 * ib);
      const float db = q_ldh(b) * (0.5f + float(aux >> 28)) * 0.5f;
      for (int h = 0; h < 2 && g2 + h < NG; h++) {
        const uint gq = 2 * h + (q >> 1);
        const uint q4 = 2 * gq + (q & 1);
        const uint gidx = b[2 + 8 * ib + q4];
        const uint s7 = (aux >> (7 * gq)) & 127u;
        const ushort sb = ushort(((s7 | ((popcount(s7) & 1u) << 7)) >> (4 * (q & 1))) & 15u);
        const uint2 e = tb.g2[gidx];
        const half4 hv = as_type<half4>(as_type<ushort4>(e) ^ ((ushort4(sb) << ushort4(15, 14, 13, 12)) & ushort4(0x8000u)));
        out[g2 + h] = half4(db * float4(hv));
      }
    }
  }
};
template <int NG> struct QDeqq<QB_IQ3S, NG> {
  static inline void run(device const uchar* row, uint k0, uint q, thread half4* out, thread const QMoeTbl& tb) {
    for (int g2 = 0; g2 < NG; g2 += 2) {
      const uint k = k0 + 16 * g2;
      device const uchar* b = row + (ulong)(k >> 8) * 110;
      const uint ib = (k >> 5) & 7;
      const uint sc4 = (uint(b[106 + (ib >> 1)]) >> (4 * (ib & 1))) & 0xFu;
      const float db = q_ldh(b) * float(1u + 2u * sc4) * 0.25f;
      const uint qh = b[66 + ib];
      const uint sg4 = q_ld32(b + 74 + 4 * ib);
      for (int h = 0; h < 2 && g2 + h < NG; h++) {
        const uint gq = 2 * h + (q >> 1);
        const uint q4 = 2 * gq + (q & 1);
        const uint idx = uint(b[2 + 8 * ib + q4]) | (((qh >> q4) & 1u) << 8);
        const ushort sb = ushort((sg4 >> (8 * gq + 4 * (q & 1))) & 15u);
        const uint2 e = tb.g2[idx];
        const half4 hv = as_type<half4>(as_type<ushort4>(e) ^ ((ushort4(sb) << ushort4(15, 14, 13, 12)) & ushort4(0x8000u)));
        out[g2 + h] = half4(db * float4(hv));
      }
    }
  }
};
template <int NG> struct QDeqq<QB_Q1_0, NG> {
  static inline void run(device const uchar* row, uint k0, uint q, thread half4* out, thread const QMoeTbl& tb) {
    (void)tb;
    device const uchar* b = row + (ulong)(k0 >> 7) * 18;
    const ushort4 dh = as_type<ushort4>(half4(as_type<half>(q_ld16(b))));
    const uint kb = k0 & 127u;
    for (int g = 0; g < NG; g++) {
      const uint k = kb + 16 * g + 4 * q;
      const ushort nq = ushort(~(uint(b[2 + (k >> 3)]) >> (k & 4)));
      out[g] = as_type<half4>(dh ^ ((ushort4(nq) << ushort4(15, 14, 13, 12)) & ushort4(0x8000u)));
    }
  }
};

template <typename Q, int TN, int TK, typename CW>
static inline void q_coop_deq(thread CW& cw, device const uchar* W, uint row_bytes, uint r0, uint k0, ushort lane,
                              thread const QMoeTbl& tb) {
  static_assert(TN % 16 == 0 && TK % 32 == 0, "layout verified for TN in {16, 32, 64}, TK in {32, 64}");
  constexpr int RB = TN / 8, NG = TK / 16;
  const uint q = (lane & 1) | ((lane >> 2) & 2), rr = ((lane >> 1) & 3) | ((lane >> 2) & 4);
  for (int rb = 0; rb < RB; rb++) {
    half4 v[NG];
    QDeqq<Q, NG>::run(W + (ulong)(r0 + rr + 8 * rb) * row_bytes, k0, q, v, tb);
    for (int g = 0; g < NG; g++) {
      const int i = 4 * (RB * g + rb);
      cw[i] = v[g].x; cw[i + 1] = v[g].y; cw[i + 2] = v[g].z; cw[i + 3] = v[g].w;
    }
  }
}

// gate/up: simdgroup tile = TM tokens x TN rows of gate AND up (two accumulators), K step TK.
template <typename Q, int TM, int TN, int TK, int NSG>
kernel void q_moe_rgu(device const half* Xg [[buffer(0)]], device half* H [[buffer(1)]],
                      constant QMoePArgs& a [[buffer(2)]], device const float* wt [[buffer(3)]],
                      device const QExpPtr* ptrs [[buffer(4)]], device const uint* offs [[buffer(5)]],
                      device const uint2* tiles [[buffer(6)]], device const uint2* tbl [[buffer(7)]],
                      threadgroup uint2* tgt [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const QMoeTbl tb = q_moe_tbl<Q, NSG>(tbl, tgt, sg, lane);
  const uint2 te = tiles[tg.y];
  const uint e = te.x, base = offs[e] + te.y, m = min(offs[e + 1] - base, (uint)TM);
  const uint r0 = (tg.x * NSG + sg) * TN;
  if (r0 >= a.inter) return;
  device const uchar* Wg = ptrs[e].g;
  device const uchar* Wu = ptrs[e].u;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)(Xg + (ulong)base * a.dim),
                                                              dextents<int32_t, 2>(a.dim, m));
  constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto wg = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto wu = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cG = op.template get_destination_cooperative_tensor<decltype(tX), decltype(wg), float>();
  auto cU = op.template get_destination_cooperative_tensor<decltype(tX), decltype(wu), float>();
  for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0; cU[i] = 0; }
  for (uint k0 = 0; k0 < a.dim; k0 += TK) {
    q_coop_deq<Q, TN, TK>(wg, Wg, a.rb_gu, r0, k0, lane, tb);
    q_coop_deq<Q, TN, TK>(wu, Wu, a.rb_gu, r0, k0, lane, tb);
    auto xs = tX.slice(k0, 0);
    op.run(xs, wg, cG);
    op.run(xs, wu, cU);
  }
  // destination layout: elements 4j..4j+3 are 4 consecutive weight rows of one token (one 8-byte H store)
  const uint16_t cap = cG.get_capacity();
  for (uint16_t i = 0; i < cap; i += 4) {
    if (i + 3 < cap && cG.is_valid_element(i) && cG.is_valid_element(i + 1) &&
        cG.is_valid_element(i + 2) && cG.is_valid_element(i + 3)) {
      auto id0 = cG.get_multidimensional_index(i);  // [0] = weight row within tile, [1] = token within tile
      auto id1 = cG.get_multidimensional_index(i + 1);
      auto id2 = cG.get_multidimensional_index(i + 2);
      auto id3 = cG.get_multidimensional_index(i + 3);
      if (id1[0] == id0[0] + 1 && id1[1] == id0[1] &&
          id2[0] == id0[0] + 2 && id2[1] == id0[1] &&
          id3[0] == id0[0] + 3 && id3[1] == id0[1]) {
        const uint r = r0 + id0[0], t = id0[1];
        if (t >= m || r >= a.inter) continue;
        if (r + 3 < a.inter) {
          const float w = base + t < a.total ? wt[base + t] : 1.f;
          const float4 g = min(float4(cG[i], cG[i + 1], cG[i + 2], cG[i + 3]), 10.f);
          const float4 u = clamp(float4(cU[i], cU[i + 1], cU[i + 2], cU[i + 3]), -10.f, 10.f);
          const half4 h = half4(g / (1.f + exp(-g)) * u * w);
          if (((r | a.inter) & 3u) == 0) {
            *(device half4*)(H + (ulong)(base + t) * a.inter + r) = h;
          } else {
            device half* dst = H + (ulong)(base + t) * a.inter + r;
            dst[0] = h[0]; dst[1] = h[1]; dst[2] = h[2]; dst[3] = h[3];
          }
          continue;
        }
      }
    }
    for (uint16_t c = 0; c < 4 && i + c < cap; ++c) {
      if (!cG.is_valid_element(i + c)) continue;
      auto ic = cG.get_multidimensional_index(i + c);
      const uint rc = r0 + ic[0], tc = ic[1];
      if (tc >= m || rc >= a.inter) continue;
      const float w = base + tc < a.total ? wt[base + tc] : 1.f;
      const float g = min(cG[i + c], 10.f);
      const float u = clamp(cU[i + c], -10.f, 10.f);
      H[(ulong)(base + tc) * a.inter + rc] = half(g / (1.f + exp(-g)) * u * w);
    }
  }
}

// ---- dense shared expert: weights pre-dequantized to half (W16: gate rows, then up rows; or down), tensor-API GEMM
// straight from device memory (the q_mm_f16 shape, 92-98% of peak). gate/up with the SwiGLU epilogue into H rows
// [total, total + n); down via q_mm_f16_64x128 into Z rows [total, total + n).
kernel void q_moe_dgu(device const half* Xg [[buffer(0)]], device half* H [[buffer(1)]], constant QMoePArgs& a [[buffer(2)]],
                      device const half* W16 [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr int TM = 64, TN = 64, TK = 64;
  const uint t0 = tg.y * TM, r0 = tg.x * TN;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)(Xg + (ulong)a.total * a.dim),
                                                              dextents<int32_t, 2>(a.dim, a.n));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tG((device half*)W16, dextents<int32_t, 2>(a.dim, a.inter));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tU((device half*)(W16 + (ulong)a.inter * a.dim),
                                                              dextents<int32_t, 2>(a.dim, a.inter));
  constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto cG = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tG), float>();
  auto cU = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tU), float>();
  for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0; cU[i] = 0; }
  for (uint k0 = 0; k0 < a.dim; k0 += TK) {
    auto xs = tX.slice(k0, t0);
    auto gs = tG.slice(k0, r0);
    auto us = tU.slice(k0, r0);
    op.run(xs, gs, cG);
    op.run(xs, us, cU);
  }
  for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
    if (!cG.is_valid_element(i)) continue;
    auto idx = cG.get_multidimensional_index(i);
    const uint r = r0 + idx[0], t = t0 + idx[1];
    if (r >= a.inter || t >= a.n) continue;
    float g = min(cG[i], 10.f), u = clamp(cU[i], -10.f, 10.f);
    H[(ulong)(a.total + t) * a.inter + r] = half(g / (1.f + exp(-g)) * u);
  }
}

template <typename Q, int TM, int TN, int TK, int NSG>
kernel void q_moe_rdown(device const half* H [[buffer(0)]], device float* Z [[buffer(1)]],
                        constant QMoePArgs& a [[buffer(2)]], device const QExpPtr* ptrs [[buffer(4)]],
                        device const uint* offs [[buffer(5)]], device const uint2* tiles [[buffer(6)]],
                        device const uint2* tbl [[buffer(7)]], threadgroup uint2* tgt [[threadgroup(0)]],
                        uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  const QMoeTbl tb = q_moe_tbl<Q, NSG>(tbl, tgt, sg, lane);
  const uint2 te = tiles[tg.y];
  const uint e = te.x, base = offs[e] + te.y, m = min(offs[e + 1] - base, (uint)TM);
  const uint r0 = (tg.x * NSG + sg) * TN;
  if (r0 >= a.dim) return;
  device const uchar* Wd = ptrs[e].d;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)(H + (ulong)base * a.inter),
                                                              dextents<int32_t, 2>(a.inter, m));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tZ(Z + (ulong)base * a.dim, dextents<int32_t, 2>(a.dim, m));
  constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto wd = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(wd), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;
  for (uint k0 = 0; k0 < a.inter; k0 += TK) {
    q_coop_deq<Q, TN, TK>(wd, Wd, a.rb_d, r0, k0, lane, tb);
    auto xs = tX.slice(k0, 0);
    op.run(xs, wd, cT);
  }
  auto zs = tZ.slice(r0, 0);
  cT.store(zs);
}

#define Q_MOER_GU1(Q, name, TM, TN, TK, NSG, PS)                                                                \
  template [[host_name("q_moe_rgu_" name "_" #TM "x" #TN "k" #TK "s" #NSG PS)]] kernel void                         \
  q_moe_rgu<Q, TM, TN, TK, NSG>(device const half*, device half*, constant QMoePArgs&, device const float*,      \
                                   device const QExpPtr*, device const uint*, device const uint2*, device const uint2*, \
                                   threadgroup uint2*, uint2, ushort, ushort);
#define Q_MOER_DN1(Q, name, TM, TN, TK, NSG, PS)                                                                \
  template [[host_name("q_moe_rdown_" name "_" #TM "x" #TN "k" #TK "s" #NSG PS)]] kernel void                       \
  q_moe_rdown<Q, TM, TN, TK, NSG>(device const half*, device float*, constant QMoePArgs&, device const QExpPtr*, \
                                     device const uint*, device const uint2*, device const uint2*, threadgroup uint2*,   \
                                     uint2, ushort, ushort);
#define Q_MOER_GU(Q, name, TM, TN, TK, NSG) Q_MOER_GU1(Q, name, TM, TN, TK, NSG, "")
#define Q_MOER_DN(Q, name, TM, TN, TK, NSG) Q_MOER_DN1(Q, name, TM, TN, TK, NSG, "")
#define Q_MOER_ALL(Q, name)                                                                                         \
  Q_MOER_GU(Q, name, 64, 16, 64, 4) Q_MOER_GU(Q, name, 48, 16, 64, 4) Q_MOER_GU(Q, name, 32, 32, 64, 4)              \
  Q_MOER_GU(Q, name, 16, 32, 64, 4) Q_MOER_GU(Q, name, 64, 16, 32, 4) Q_MOER_GU(Q, name, 48, 16, 32, 4)              \
  Q_MOER_GU(Q, name, 32, 32, 32, 4) Q_MOER_GU(Q, name, 16, 32, 32, 4)                                               \
  Q_MOER_DN(Q, name, 64, 32, 32, 4) Q_MOER_DN(Q, name, 48, 32, 32, 4) Q_MOER_DN(Q, name, 32, 64, 32, 4)              \
  Q_MOER_DN(Q, name, 16, 64, 32, 4)
Q_MOER_ALL(QB_IQ1S, "iq1_s")
Q_MOER_ALL(QB_IQ1M, "iq1_m")
Q_MOER_ALL(QB_IQ2XXS, "iq2_xxs")
Q_MOER_ALL(QB_IQ2XS, "iq2_xs")
Q_MOER_ALL(QB_IQ2S, "iq2_s")
Q_MOER_ALL(QB_IQ3XXS, "iq3_xxs")
Q_MOER_ALL(QB_IQ3S, "iq3_s")
Q_MOER_ALL(QB_Q2K, "q2_k")
Q_MOER_ALL(QB_Q3K, "q3_k")
Q_MOER_ALL(QB_Q4K, "q4_k")
Q_MOER_ALL(QB_MXFP4, "mxfp4")
Q_MOER_ALL(QB_Q1_0, "q1_0")
// shared expert through the grouped kernels (MACSEEK_MOEP_SHDENSE=0)
Q_MOER_GU(QB_Q5K, "q5_k", 32, 32, 32, 4) Q_MOER_DN(QB_Q5K, "q5_k", 32, 64, 32, 4)
Q_MOER_GU(QB_Q6K, "q6_k", 32, 32, 32, 4) Q_MOER_DN(QB_Q6K, "q6_k", 32, 64, 32, 4)
Q_MOER_GU(QB_Q8_0, "q8_0", 32, 32, 32, 4) Q_MOER_DN(QB_Q8_0, "q8_0", 32, 64, 32, 4)
Q_MOER_GU(QB_BF16, "bf16", 32, 32, 32, 4) Q_MOER_DN(QB_BF16, "bf16", 32, 64, 32, 4)

// Runtime layout probe for q_coop_deq: checks that the GPU's right-input cooperative-tensor layout for
// matmul2d<(TM, TN, TK, transpose_right), execution_simdgroup> matches q_coop_deq across all 12 instantiated shapes.
// Grid 1, 32 threads (1 simdgroup). out[lane] == 0 on all lanes iff every shape matches.
template <int TM, int TN, int TK>
static inline int q_moe_check_shape(device half* Xbuf, device float* Zbuf, ushort lane) {
  constexpr int RB = TN / 8, NG = TK / 16, CAP = 4 * RB * NG;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(Xbuf, dextents<int32_t, 2>(TK, TM));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tZ(Zbuf, dextents<int32_t, 2>(TN, TM));
  constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto cw = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(cw), float>();
  if (cw.get_capacity() != CAP) return 1000;
  uint inv = 0;
  for (uint16_t i = 0; i < CAP; ++i) {
    if (!cw.is_valid_element(i)) inv++;
  }
  if (simd_sum(inv) != 0u) return int(inv) + 1000;
  const int q = int((lane & 1u) | ((lane >> 2) & 2u));
  const int rr = int(((lane >> 1) & 3u) | ((lane >> 2) & 4u));
  int bad = 0;
  for (int gbase = 0; gbase < NG; gbase++) {
    const int kbase = 16 * gbase;
    for (int idx = lane; idx < TM * TK; idx += 32) {
      const int t = idx / TK, k = idx - t * TK;
      Xbuf[idx] = (t < 16 && k == kbase + t) ? half(1.f) : half(0.f);
    }
    for (int idx = lane; idx < TM * TN; idx += 32) Zbuf[idx] = -1.f;
    threadgroup_barrier(mem_flags::mem_device);
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.f;
    for (int rb = 0; rb < RB; rb++) {
      const int r = rr + 8 * rb;
      for (int g = 0; g < NG; g++) {
        const int i = 4 * (RB * g + rb);
        for (int c = 0; c < 4; c++) {
          cw[i + c] = (g == gbase) ? half(float(r * 16 + (4 * q + c) + 1)) : half(0.f);
        }
      }
    }
    auto xs = tX.slice(0, 0);
    op.run(xs, cw, cT);
    auto zs = tZ.slice(0, 0);
    cT.store(zs);
    threadgroup_barrier(mem_flags::mem_device);
    for (int idx = lane; idx < TM * TN; idx += 32) {
      const int t = idx / TN, r = idx - t * TN;
      const float expect = (t < 16) ? float(r * 16 + t + 1) : 0.f;
      if (Zbuf[idx] != expect) bad++;
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
  return bad;
}

kernel void q_moe_layout_check(device half* Xbuf [[buffer(0)]], device float* Zbuf [[buffer(1)]],
                               device int* out [[buffer(2)]], ushort lane [[thread_index_in_simdgroup]]) {
  int bad = 0;
  bad += q_moe_check_shape<64, 16, 64>(Xbuf, Zbuf, lane);
  bad += q_moe_check_shape<48, 16, 64>(Xbuf, Zbuf, lane);
  bad += q_moe_check_shape<32, 32, 64>(Xbuf, Zbuf, lane);
  bad += q_moe_check_shape<16, 32, 64>(Xbuf, Zbuf, lane);
  bad += q_moe_check_shape<64, 16, 32>(Xbuf, Zbuf, lane);
  bad += q_moe_check_shape<48, 16, 32>(Xbuf, Zbuf, lane);
  bad += q_moe_check_shape<32, 32, 32>(Xbuf, Zbuf, lane);
  bad += q_moe_check_shape<16, 32, 32>(Xbuf, Zbuf, lane);
  bad += q_moe_check_shape<64, 32, 32>(Xbuf, Zbuf, lane);
  bad += q_moe_check_shape<48, 32, 32>(Xbuf, Zbuf, lane);
  bad += q_moe_check_shape<32, 64, 32>(Xbuf, Zbuf, lane);
  bad += q_moe_check_shape<16, 64, 32>(Xbuf, Zbuf, lane);
  out[lane] = bad;
}


kernel void q_moe_reduce(device const float* Z [[buffer(0)]], device float* Y [[buffer(1)]],
                         constant QMoePArgs& a [[buffer(2)]], device const int* slot_of [[buffer(3)]],
                         constant uint& has_shared [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint t = gid.y, c4 = gid.x;
  if (t >= a.n || c4 >= a.dim / 4) return;
  float4 s = has_shared ? ((device const float4*)(Z + (ulong)(a.total + t) * a.dim))[c4] : float4(0);
  bool any = has_shared != 0;
  for (uint k = 0; k < a.k_per_token; k++) {
    const int i = slot_of[t * a.k_per_token + k];
    if (i >= 0) { s += ((device const float4*)(Z + (ulong)i * a.dim))[c4]; any = true; }
  }
  if (!any) return;  // token has no expert in this call: Y unchanged (saves the Y read + write)
  device float4* y = (device float4*)(Y + (ulong)t * a.dim) + c4;
  *y += s;
}

#define Q_MOEP_INST1(Q, name, TM)                                                                                 \
  template [[host_name("q_moe_mm_gu_" name "_m" #TM)]] kernel void q_moe_mm_gu<Q, TM, 64, 4>(device const half*,  \
      device half*, constant QMoePArgs&, device const float*, device const QExpPtr*, device const uint*,           \
      device const uint2*, threadgroup half*, uint2, ushort);                                                      \
  template [[host_name("q_moe_mm_down_" name "_m" #TM)]] kernel void q_moe_mm_down<Q, TM, 64, 4>(                 \
      device const half*, device float*, constant QMoePArgs&, device const QExpPtr*, device const uint*,           \
      device const uint2*, threadgroup half*, uint2, ushort);
#define Q_MOEP_INST(Q, name) Q_MOEP_INST1(Q, name, 64) Q_MOEP_INST1(Q, name, 128)
Q_MOEP_INST(QB_IQ1S, "iq1_s")
Q_MOEP_INST(QB_IQ1M, "iq1_m")
Q_MOEP_INST(QB_IQ2XXS, "iq2_xxs")
Q_MOEP_INST(QB_IQ2XS, "iq2_xs")
Q_MOEP_INST(QB_IQ2S, "iq2_s")
Q_MOEP_INST(QB_IQ3XXS, "iq3_xxs")
Q_MOEP_INST(QB_IQ3S, "iq3_s")
Q_MOEP_INST(QB_Q2K, "q2_k")
Q_MOEP_INST(QB_Q3K, "q3_k")
Q_MOEP_INST(QB_Q4K, "q4_k")
Q_MOEP_INST(QB_Q5K, "q5_k")
Q_MOEP_INST(QB_Q6K, "q6_k")
Q_MOEP_INST(QB_Q8_0, "q8_0")
Q_MOEP_INST(QB_BF16, "bf16")
Q_MOEP_INST(QB_MXFP4, "mxfp4")
Q_MOEP_INST(QB_Q1_0, "q1_0")
