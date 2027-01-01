// Attention module: sparse attention with per-head sink over window rows (ring / prefill chunk) + top-k compressed
// rows, single shared K==V latent (512 dims), 64 heads. simdgroup-matrix flash-style kernel.
#include "attn_common.h"

struct AttnSparseArgs {
  int start;           // absolute position of query 0
  int nq;
  int chunk_start;     // window positions >= chunk_start come from chunk rows (pos - chunk_start), else ring[pos%128]
  int ntop;            // compressed rows listed per query (0 for ratio-0 layers)
  int splits;          // > 1: write partials for attn_sparse_combine (decode split-K); 1: final output
  int rows_per_split;  // multiple of 16
  float scale;         // 512^-0.5
};

constant constexpr int ATTN_LDK = 520;  // padded row stride (halves) of the staged rows

inline void attn_store_f2(device float* dst, float2 v) { *(device float2*)dst = v; }
inline void attn_store_f2(coherent(device) device float* dst, float2 v) { *(coherent(device) device float2*)dst = v; }
inline float4 attn_load_f4(device const float* src) { return *(device const float4*)src; }
inline float4 attn_load_f4(coherent(device) device const float* src) {
  return *(coherent(device) device const float4*)src;
}

// grid (64/(8*HT) head groups, splits, nq), 32*NSG threads. HT = head tiles of 8 per threadgroup; NSG simdgroups,
// simdgroup s owns latent dims [s*DPS, (s+1)*DPS) with DPS = 512/NSG. Per 16-row chunk: gather rows into threadgroup
// memory, S = Q K^T (partial over each simdgroup's dims, reduced through threadgroup memory), online softmax with
// running max/sum per head, O += P V. Per-thread state: Q fragments HT*DPS/8, O fragments HT*DPS/8.
template <int HT, int NSG, typename PPart, typename PMl>
inline void attn_sparse_impl(device const float* q, device const half* ring, device const half* chunk,
                             device const half* ckv, device const int* topk, device const float* sinks,
                             device const float2* tab, device float* out, PPart part, PMl ml,
                             constant AttnSparseArgs& a, uint3 tg, ushort t, ushort sg, ushort ln,
                             threadgroup half* Ks, threadgroup float* Sp, threadgroup half* Ps, threadgroup float* As,
                             threadgroup int* vflag, threadgroup float* Ms, threadgroup float* Ls) {
  constexpr int HG = 8 * HT;       // heads per threadgroup
  constexpr int NT = 32 * NSG;     // threads
  constexpr int DPS = 512 / NSG;   // dims per simdgroup
  constexpr int KT = DPS / 8;      // 8-wide tiles per simdgroup
  constexpr int LPH = NT / HG;     // softmax lanes per head
  constexpr int RPL = 16 / LPH;    // rows per lane
  static_assert(LPH <= 16 && RPL >= 1, "softmax mapping");
  constexpr int TPR = NT / 16;     // gather threads per row
  constexpr int U4 = 512 / TPR / 8;  // uint4 per gather thread
  const int h0 = int(tg.x) * HG, split = int(tg.y), qi = int(tg.z);
  const int p = a.start + qi;
  // ---- stage Q (HG heads x 512, rope on dims 448..511) as half, keep in registers as 8x8 fragments ----
  {
    device const float4* qs = (device const float4*)(q + ((size_t)qi * ATTN_H + h0) * ATTN_D);
    for (int i = t; i < HG * 128; i += NT) {
      int hh = i >> 7, c4 = i & 127;
      float4 x = qs[i];
      if (c4 >= 112) {
        int pi = 2 * (c4 - 112);
        x.xy = attn_rot(x.xy, tab[(size_t)p * 32 + pi]);
        x.zw = attn_rot(x.zw, tab[(size_t)p * 32 + pi + 1]);
      }
      *(threadgroup half4*)(Ks + hh * ATTN_LDK + c4 * 4) = half4(x);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_half8x8 qa[HT][KT];
  for (int ht = 0; ht < HT; ht++)
    for (int kk = 0; kk < KT; kk++) simdgroup_load(qa[ht][kk], Ks + ht * 8 * ATTN_LDK + sg * DPS + kk * 8, ATTN_LDK);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 o[HT][KT];
  for (int ht = 0; ht < HT; ht++) for (int dt = 0; dt < KT; dt++) o[ht][dt] = simdgroup_float8x8(0);
  const ushort fm = attn_frag_row(ln), fn = attn_frag_col(ln);
  const int hh = t / LPH, c = (t % LPH) * RPL;  // softmax ownership: head hh, rows c..c+RPL-1 of each chunk
  float m_run = -INFINITY, l_run = 0;
  const int R = ATTN_W + a.ntop;
  const int r_begin = split * a.rows_per_split, r_end = min(R, r_begin + a.rows_per_split);
  for (int r0 = r_begin; r0 < r_end; r0 += 16) {
    {  // gather 16 rows: TPR threads per row
      int rr = t / TPR, pt = t % TPR, r = r0 + rr;
      device const half* src = nullptr;
      if (r < r_end) {
        if (r < ATTN_W) {
          int wp = p - (ATTN_W - 1) + r;
          if (wp >= 0) src = wp >= a.chunk_start ? chunk + (size_t)(wp - a.chunk_start) * ATTN_D : ring + (size_t)(wp % ATTN_W) * ATTN_D;
        } else {
          int id = topk[(size_t)qi * a.ntop + (r - ATTN_W)];
          if (id >= 0) src = ckv + (size_t)id * ATTN_D;
        }
      }
      if (pt == 0) vflag[rr] = src != nullptr;
      threadgroup uint4* dst = (threadgroup uint4*)(Ks + rr * ATTN_LDK) + pt;
      if (src) {
        device const uint4* s4 = (device const uint4*)src + pt;
        for (int j = 0; j < U4; j++) dst[j * TPR] = s4[j * TPR];
      } else {
        for (int j = 0; j < U4; j++) dst[j * TPR] = uint4(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int any = simd_or(ln < 16 ? vflag[ln] : 0);
    if (any) {
      simdgroup_float8x8 sacc[HT][2];
      for (int ht = 0; ht < HT; ht++) for (int rt = 0; rt < 2; rt++) sacc[ht][rt] = simdgroup_float8x8(0);
      for (int kk = 0; kk < KT; kk++)
        for (int rt = 0; rt < 2; rt++) {
          simdgroup_half8x8 kb;
          simdgroup_load(kb, Ks + rt * 8 * ATTN_LDK + sg * DPS + kk * 8, ATTN_LDK, ulong2(0, 0), true);
          for (int ht = 0; ht < HT; ht++) simdgroup_multiply_accumulate(sacc[ht][rt], qa[ht][kk], kb, sacc[ht][rt]);
        }
      for (int ht = 0; ht < HT; ht++)
        for (int rt = 0; rt < 2; rt++) simdgroup_store(sacc[ht][rt], Sp + sg * (HG * 16) + ht * 8 * 16 + rt * 8, 16);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float sv[RPL];
      float mx = -INFINITY;
      for (int j = 0; j < RPL; j++) {
        float x = 0;
        for (int g = 0; g < NSG; g++) x += Sp[g * (HG * 16) + hh * 16 + c + j];
        sv[j] = vflag[c + j] ? x * a.scale : -INFINITY;
        mx = max(mx, sv[j]);
      }
      for (int sh = 1; sh < LPH; sh <<= 1) mx = max(mx, simd_shuffle_xor(mx, sh));
      float m_new = max(m_run, mx);
      float alpha = 1, ps = 0;
      float pv[RPL];
      for (int j = 0; j < RPL; j++) pv[j] = 0;
      if (m_new != -INFINITY) {
        alpha = exp(m_run - m_new);
        for (int j = 0; j < RPL; j++) { pv[j] = exp(sv[j] - m_new); ps += pv[j]; }
      }
      for (int sh = 1; sh < LPH; sh <<= 1) ps += simd_shuffle_xor(ps, sh);
      l_run = l_run * alpha + ps;
      m_run = m_new;
      for (int j = 0; j < RPL; j++) Ps[hh * 16 + c + j] = half(pv[j]);
      if ((t % LPH) == 0) As[hh] = alpha;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float al[HT];
      for (int ht = 0; ht < HT; ht++) al[ht] = As[ht * 8 + fm];
      simdgroup_half8x8 pa[HT][2];
      for (int ht = 0; ht < HT; ht++)
        for (int rt = 0; rt < 2; rt++) simdgroup_load(pa[ht][rt], Ps + ht * 8 * 16 + rt * 8, 16);
      for (int dt = 0; dt < KT; dt++) {
        for (int ht = 0; ht < HT; ht++) {
          o[ht][dt].thread_elements()[0] *= al[ht];
          o[ht][dt].thread_elements()[1] *= al[ht];
        }
        for (int rt = 0; rt < 2; rt++) {
          simdgroup_half8x8 vb;
          simdgroup_load(vb, Ks + rt * 8 * ATTN_LDK + sg * DPS + dt * 8, ATTN_LDK);
          for (int ht = 0; ht < HT; ht++) simdgroup_multiply_accumulate(o[ht][dt], pa[ht][rt], vb, o[ht][dt]);
        }
      }
    }
    if (r0 + 16 < r_end) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if ((t % LPH) == 0) { Ms[hh] = m_run; Ls[hh] = l_run; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int ht = 0; ht < HT; ht++) {
    const int head = ht * 8 + fm, hgl = h0 + head;
    float mh = Ms[head], lh = Ls[head];
    if (a.splits == 1) {
      float sink = sinks[hgl];
      float mm = max(mh, sink);
      float em = exp(mh - mm);
      float f = em / (lh * em + exp(sink - mm));
      device float* dst = out + ((size_t)qi * ATTN_H + hgl) * ATTN_D;
      for (int dt = 0; dt < KT; dt++) {
        int d = sg * DPS + dt * 8 + fn;
        auto e = o[ht][dt].thread_elements();
        float2 v = float2(e[0], e[1]) * f;
        if (d >= ATTN_D - ATTN_RD) v = attn_rot_inv(v, tab[(size_t)p * 32 + (d - (ATTN_D - ATTN_RD)) / 2]);
        *(device float2*)(dst + d) = v;
      }
    } else {
      PPart dst = part + ((size_t)split * ATTN_H + hgl) * ATTN_D;
      for (int dt = 0; dt < KT; dt++) {
        int d = sg * DPS + dt * 8 + fn;
        auto e = o[ht][dt].thread_elements();
        attn_store_f2(dst + d, float2(e[0], e[1]));
      }
      if (sg == 0 && (ln & 0x9) == 0) ml[split * ATTN_H + hgl] = float2(mh, lh);  // lanes with fn==0
    }
  }
}

#define ATTN_SPARSE_KERNEL(NAME, HT, NSG)                                                                         \
  kernel void NAME(device const float* q [[buffer(0)]], device const half* ring [[buffer(1)]],                     \
                   device const half* chunk [[buffer(2)]], device const half* ckv [[buffer(3)]],                   \
                   device const int* topk [[buffer(4)]], device const float* sinks [[buffer(5)]],                  \
                   device const float2* tab [[buffer(6)]], device float* out [[buffer(7)]],                        \
                   device float* part [[buffer(8)]], device float2* ml [[buffer(9)]],                              \
                   constant AttnSparseArgs& a [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]],           \
                   ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],         \
                   ushort ln [[thread_index_in_simdgroup]]) {                                                      \
    threadgroup half Ks[16 * ATTN_LDK];                                                                            \
    threadgroup float Sp[NSG * 8 * HT * 16];                                                                       \
    threadgroup half Ps[8 * HT * 16];                                                                              \
    threadgroup float As[8 * HT], Ms[8 * HT], Ls[8 * HT];                                                          \
    threadgroup int vflag[16];                                                                                     \
    attn_sparse_impl<HT, NSG>(q, ring, chunk, ckv, topk, sinks, tab, out, part, ml, a, tg, t, sg, ln, Ks, Sp, Ps,  \
                              As, vflag, Ms, Ls);                                                                  \
  }
ATTN_SPARSE_KERNEL(attn_sparse_h8, 1, 4)    // 8 heads, 128 threads
ATTN_SPARSE_KERNEL(attn_sparse_h16, 2, 8)   // 16 heads, 256 threads (64 dims per simdgroup)

template <typename PPart, typename PMl>
inline void attn_sparse_combine_head(PPart part, PMl ml, device const float* sinks, device const float2* tab,
                                     device float* out, int pos, int splits, int h, ushort t) {
  float sink = sinks[h];
  float M = sink;
  for (int s = 0; s < splits; s++) M = max(M, ml[s * ATTN_H + h].x);
  float L = exp(sink - M);
  float4 acc = 0;
  for (int s = 0; s < splits; s++) {
    float2 v = ml[s * ATTN_H + h];
    float w = exp(v.x - M);
    L += w * v.y;
    acc += w * attn_load_f4(part + ((size_t)s * ATTN_H + h) * ATTN_D + t * 4);
  }
  float4 o = acc / L;
  if (t >= 112) {
    int pi = 2 * (t - 112);
    o.xy = attn_rot_inv(o.xy, tab[(size_t)pos * 32 + pi]);
    o.zw = attn_rot_inv(o.zw, tab[(size_t)pos * 32 + pi + 1]);
  }
  ((device float4*)(out + (size_t)h * ATTN_D))[t] = o;
}

struct AttnCombArgs { int pos; int splits; };
// grid (64 heads), 128 threads x 4 dims: merge split partials, sink, normalize, inverse rope -> out [64][512]
kernel void attn_sparse_combine(device const float* part [[buffer(0)]], device const float2* ml [[buffer(1)]],
                                device const float* sinks [[buffer(2)]], device const float2* tab [[buffer(3)]],
                                device float* out [[buffer(4)]], constant AttnCombArgs& a [[buffer(5)]],
                                uint h [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
  attn_sparse_combine_head(part, ml, sinks, tab, out, a.pos, a.splits, int(h), t);
}

// ---- decode: sparse attention + split-K combine in ONE dispatch (MACSEEK_DEC_COMBINE) ----
// Every threadgroup runs attn_sparse_impl (partials as in the split path); the last threadgroup of each head group to
// finish (device atomic counter per head group, reset by that threadgroup) then merges the partials of its heads with
// exactly attn_sparse_combine's arithmetic (thread t of 128 owns dims 4t..4t+3 of each head) -> bit-identical output.
inline bool attn_last_group(device atomic_uint* counter, uint n_groups, ushort tid, threadgroup uint* flag) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    uint t = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    *flag = (t == n_groups - 1) ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bool last = *flag != 0;
  if (last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  return last;
}

#define ATTN_SPARSE_LC_KERNEL(NAME, HT, NSG, BATCHED)                                                             \
  kernel void NAME(device const float* q [[buffer(0)]], device const half* ring [[buffer(1)]],                     \
                   device const half* chunk [[buffer(2)]], device const half* ckv [[buffer(3)]],                   \
                   device const int* topk [[buffer(4)]], device const float* sinks [[buffer(5)]],                  \
                   device const float2* tab [[buffer(6)]], device float* out [[buffer(7)]],                        \
                   coherent(device) device float* part [[buffer(8)]],                                              \
                   coherent(device) device float2* ml [[buffer(9)]],                                               \
                   constant AttnSparseArgs& a [[buffer(10)]], device atomic_uint* cnt [[buffer(11)]],              \
                   uint3 tg [[threadgroup_position_in_grid]],                                                      \
                   ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],         \
                   ushort ln [[thread_index_in_simdgroup]]) {                                                      \
    threadgroup half Ks[16 * ATTN_LDK];                                                                            \
    threadgroup float Sp[NSG * 8 * HT * 16];                                                                       \
    threadgroup half Ps[8 * HT * 16];                                                                              \
    threadgroup float As[8 * HT], Ms[8 * HT], Ls[8 * HT];                                                          \
    threadgroup int vflag[16];                                                                                     \
    threadgroup uint flag;                                                                                         \
    const int qi = (BATCHED) ? int(tg.y) : 0;                                                                      \
    const uint3 tg_impl = (BATCHED) ? uint3(tg.x, tg.z, tg.y) : tg;                                                \
    const size_t part_off = (BATCHED) ? (size_t)qi * (size_t)a.splits * ATTN_H * ATTN_D : 0;                       \
    const size_t ml_off = (BATCHED) ? (size_t)qi * (size_t)a.splits * ATTN_H : 0;                                  \
    coherent(device) device float* part_q = part + part_off;                                                       \
    coherent(device) device float2* ml_q = ml + ml_off;                                                            \
    device float* out_q = (BATCHED) ? out + (size_t)qi * ATTN_H * ATTN_D : out;                                    \
    device atomic_uint* cnt_q = (BATCHED) ? cnt + qi * 16 + tg.x : cnt + tg.x;                                     \
    attn_sparse_impl<HT, NSG>(q, ring, chunk, ckv, topk, sinks, tab, out, part_q, ml_q, a, tg_impl, t, sg, ln,     \
                              Ks, Sp, Ps, As, vflag, Ms, Ls);                                                      \
    if (!attn_last_group(cnt_q, uint(a.splits), t, &flag)) return;                                                 \
    if (t < 128) {  /* outer hh loop cuts 56 live float regs down to 7 -> higher occupancy; bit-identical */       \
      constexpr int HG = 8 * HT;                                                                                   \
      const int hb = int(tg.x) * HG;                                                                               \
      for (int hh = 0; hh < HG; hh++)                                                                              \
        attn_sparse_combine_head(part_q, ml_q, sinks, tab, out_q, a.start + qi, a.splits, hb + hh, t);             \
    }                                                                                                              \
    if (t == 0) atomic_store_explicit(cnt_q, 0u, memory_order_relaxed);                                            \
  }
ATTN_SPARSE_LC_KERNEL(attn_sparse_lc_h8, 1, 4, 0)
ATTN_SPARSE_LC_KERNEL(attn_sparse_lc_h16, 2, 8, 0)

// Batched 3D verify fused sparse attention + split-K combine: grid (kH/(8*HT), n, splits).
// Scheduling (head_group, token) inside each split keeps the shared window + top-k KV rows hot in L2 across all n
// tokens in one single dispatch per layer (160 -> 40 dispatches at K=4), bit-identical to n calls of attn_sparse_lc.
ATTN_SPARSE_LC_KERNEL(attn_sparse_lc_h8_n, 1, 4, 1)
ATTN_SPARSE_LC_KERNEL(attn_sparse_lc_h16_n, 2, 8, 1)

// ---- 8-row staged packed h8 variants (<= 16 KiB threadgroup SRAM, MACSEEK_ATTN_DEC_PACKED) ----
// Staging 8 KV rows at a time in Ks[8 * ATTN_LDK] (8,320 B instead of 16,640 B) reduces total threadgroup memory to
// 10,784 B (non-combined) / 10,788 B (fused combine), enabling 2-3 resident threadgroups per Apple Silicon GPU core
// while keeping the 16-row online softmax and rt=0 -> rt=1 P*V accumulation order 0-ULP bit-exact with baseline.
inline device const half* attn_sparse_rowp(device const half* ring, device const half* chunk, device const half* ckv,
                                           device const int* topk, constant AttnSparseArgs& a, int qi, int p, int r,
                                           int r_end) {
  if (r >= r_end) return nullptr;
  if (r < ATTN_W) {
    int wp = p - (ATTN_W - 1) + r;
    if (wp < 0) return nullptr;
    return wp >= a.chunk_start ? chunk + (size_t)(wp - a.chunk_start) * ATTN_D
                               : ring + (size_t)(wp % ATTN_W) * ATTN_D;
  }
  int id = topk[(size_t)qi * a.ntop + (r - ATTN_W)];
  return id >= 0 ? ckv + (size_t)id * ATTN_D : nullptr;
}

template <int TPR8, int U4_8>
inline void attn_sparse_gather8(device const half* ring, device const half* chunk, device const half* ckv,
                                device const int* topk, constant AttnSparseArgs& a, int qi, int p, int r_base,
                                int r_end, ushort t, threadgroup half* Ks, threadgroup int* vflag, int vflag_base,
                                bool write_vflag) {
  int rr8 = t / TPR8, pt8 = t % TPR8, r = r_base + rr8;
  device const half* src = attn_sparse_rowp(ring, chunk, ckv, topk, a, qi, p, r, r_end);
  if (write_vflag && pt8 == 0) vflag[vflag_base + rr8] = src != nullptr;
  threadgroup uint4* dst = (threadgroup uint4*)(Ks + rr8 * ATTN_LDK) + pt8;
  if (src) {
    device const uint4* s4 = (device const uint4*)src + pt8;
    for (int j = 0; j < U4_8; j++) dst[j * TPR8] = s4[j * TPR8];
  } else {
    for (int j = 0; j < U4_8; j++) dst[j * TPR8] = uint4(0);
  }
}

template <int HT, int NSG, typename PPart, typename PMl>
inline void attn_sparse_impl_packed(device const float* q, device const half* ring, device const half* chunk,
                                    device const half* ckv, device const int* topk, device const float* sinks,
                                    device const float2* tab, device float* out, PPart part, PMl ml,
                                    constant AttnSparseArgs& a, uint3 tg, ushort t, ushort sg, ushort ln,
                                    threadgroup half* Ks, threadgroup float* Sp, threadgroup half* Ps,
                                    threadgroup float* As, threadgroup int* vflag, threadgroup float* Ms,
                                    threadgroup float* Ls) {
  static_assert(HT == 1, "8-row packed Ks stages 8 heads (HT == 1)");
  constexpr int HG = 8 * HT;         // 8 heads per threadgroup
  constexpr int NT = 32 * NSG;       // 128 threads
  constexpr int DPS = 512 / NSG;     // 128 dims per simdgroup
  constexpr int KT = DPS / 8;        // 16 8-wide tiles per simdgroup
  constexpr int LPH = NT / HG;       // 16 softmax lanes per head
  constexpr int RPL = 16 / LPH;      // 1 row per lane
  static_assert(LPH <= 16 && RPL >= 1, "softmax mapping");
  constexpr int TPR8 = NT / 8;       // 16 gather threads per row (8 rows)
  constexpr int U4_8 = 512 / TPR8 / 8;  // 4 uint4 per gather thread
  static_assert(NT % 8 == 0 && (512 % (TPR8 * 8)) == 0, "8-row gather mapping");
  const int h0 = int(tg.x) * HG, split = int(tg.y), qi = int(tg.z);
  const int p = a.start + qi;
  // ---- stage Q (8 heads x 512, rope on dims 448..511) in Ks[8 * ATTN_LDK] ----
  {
    device const float4* qs = (device const float4*)(q + ((size_t)qi * ATTN_H + h0) * ATTN_D);
    for (int i = t; i < HG * 128; i += NT) {
      int hh = i >> 7, c4 = i & 127;
      float4 x = qs[i];
      if (c4 >= 112) {
        int pi = 2 * (c4 - 112);
        x.xy = attn_rot(x.xy, tab[(size_t)p * 32 + pi]);
        x.zw = attn_rot(x.zw, tab[(size_t)p * 32 + pi + 1]);
      }
      *(threadgroup half4*)(Ks + hh * ATTN_LDK + c4 * 4) = half4(x);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_half8x8 qa[HT][KT];
  for (int ht = 0; ht < HT; ht++)
    for (int kk = 0; kk < KT; kk++) simdgroup_load(qa[ht][kk], Ks + ht * 8 * ATTN_LDK + sg * DPS + kk * 8, ATTN_LDK);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 o[HT][KT];
  for (int ht = 0; ht < HT; ht++) for (int dt = 0; dt < KT; dt++) o[ht][dt] = simdgroup_float8x8(0);
  const ushort fm = attn_frag_row(ln), fn = attn_frag_col(ln);
  const int hh = t / LPH, c = (t % LPH) * RPL;
  float m_run = -INFINITY, l_run = 0;
  const int R = ATTN_W + a.ntop;
  const int r_begin = split * a.rows_per_split, r_end = min(R, r_begin + a.rows_per_split);
  for (int r0 = r_begin; r0 < r_end; r0 += 16) {
    // 1) Gather rt = 1 (rows r0+8..r0+15) into Ks[0..7], compute sacc[0][1] -> Sp[..., +8] if any1 != 0.
    attn_sparse_gather8<TPR8, U4_8>(ring, chunk, ckv, topk, a, qi, p, r0 + 8, r_end, t, Ks, vflag, 8, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int any1 = simd_or(ln < 8 ? vflag[8 + ln] : 0);
    if (any1) {
      simdgroup_float8x8 sacc1[HT];
      for (int ht = 0; ht < HT; ht++) sacc1[ht] = simdgroup_float8x8(0);
      for (int kk = 0; kk < KT; kk++) {
        simdgroup_half8x8 kb;
        simdgroup_load(kb, Ks + sg * DPS + kk * 8, ATTN_LDK, ulong2(0, 0), true);
        for (int ht = 0; ht < HT; ht++) simdgroup_multiply_accumulate(sacc1[ht], qa[ht][kk], kb, sacc1[ht]);
      }
      for (int ht = 0; ht < HT; ht++)
        simdgroup_store(sacc1[ht], Sp + sg * (HG * 16) + ht * 8 * 16 + 8, 16);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // 2) Gather rt = 0 (rows r0..r0+7) into Ks[0..7], compute sacc[0][0] -> Sp[..., +0] if any0 != 0.
    attn_sparse_gather8<TPR8, U4_8>(ring, chunk, ckv, topk, a, qi, p, r0, r_end, t, Ks, vflag, 0, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int any0 = simd_or(ln < 8 ? vflag[ln] : 0);
    if (any0 || any1) {
      if (any0) {
        simdgroup_float8x8 sacc0[HT];
        for (int ht = 0; ht < HT; ht++) sacc0[ht] = simdgroup_float8x8(0);
        for (int kk = 0; kk < KT; kk++) {
          simdgroup_half8x8 kb;
          simdgroup_load(kb, Ks + sg * DPS + kk * 8, ATTN_LDK, ulong2(0, 0), true);
          for (int ht = 0; ht < HT; ht++) simdgroup_multiply_accumulate(sacc0[ht], qa[ht][kk], kb, sacc0[ht]);
        }
        for (int ht = 0; ht < HT; ht++)
          simdgroup_store(sacc0[ht], Sp + sg * (HG * 16) + ht * 8 * 16, 16);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // 3) 16-row online softmax (bit-identical to baseline attn_sparse_impl).
      float sv[RPL];
      float mx = -INFINITY;
      for (int j = 0; j < RPL; j++) {
        float x = 0;
        for (int g = 0; g < NSG; g++) x += Sp[g * (HG * 16) + hh * 16 + c + j];
        sv[j] = vflag[c + j] ? x * a.scale : -INFINITY;
        mx = max(mx, sv[j]);
      }
      for (int sh = 1; sh < LPH; sh <<= 1) mx = max(mx, simd_shuffle_xor(mx, sh));
      float m_new = max(m_run, mx);
      float alpha = 1, ps = 0;
      float pv[RPL];
      for (int j = 0; j < RPL; j++) pv[j] = 0;
      if (m_new != -INFINITY) {
        alpha = exp(m_run - m_new);
        for (int j = 0; j < RPL; j++) { pv[j] = exp(sv[j] - m_new); ps += pv[j]; }
      }
      for (int sh = 1; sh < LPH; sh <<= 1) ps += simd_shuffle_xor(ps, sh);
      l_run = l_run * alpha + ps;
      m_run = m_new;
      for (int j = 0; j < RPL; j++) Ps[hh * 16 + c + j] = half(pv[j]);
      if ((t % LPH) == 0) As[hh] = alpha;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // 4) P * V: reuse rt = 0 already resident in Ks[0..7], then re-gather rt = 1 if any1 != 0.
      float al[HT];
      for (int ht = 0; ht < HT; ht++) al[ht] = As[ht * 8 + fm];
      simdgroup_half8x8 pa[HT][2];
      for (int ht = 0; ht < HT; ht++)
        for (int rt = 0; rt < 2; rt++) simdgroup_load(pa[ht][rt], Ps + ht * 8 * 16 + rt * 8, 16);
      for (int dt = 0; dt < KT; dt++) {
        for (int ht = 0; ht < HT; ht++) {
          o[ht][dt].thread_elements()[0] *= al[ht];
          o[ht][dt].thread_elements()[1] *= al[ht];
        }
        simdgroup_half8x8 vb;
        simdgroup_load(vb, Ks + sg * DPS + dt * 8, ATTN_LDK);
        for (int ht = 0; ht < HT; ht++) simdgroup_multiply_accumulate(o[ht][dt], pa[ht][0], vb, o[ht][dt]);
      }
      if (any1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        attn_sparse_gather8<TPR8, U4_8>(ring, chunk, ckv, topk, a, qi, p, r0 + 8, r_end, t, Ks, vflag, 8, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int dt = 0; dt < KT; dt++) {
          simdgroup_half8x8 vb;
          simdgroup_load(vb, Ks + sg * DPS + dt * 8, ATTN_LDK);
          for (int ht = 0; ht < HT; ht++) simdgroup_multiply_accumulate(o[ht][dt], pa[ht][1], vb, o[ht][dt]);
        }
      }
    }
    if (r0 + 16 < r_end) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if ((t % LPH) == 0) { Ms[hh] = m_run; Ls[hh] = l_run; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int ht = 0; ht < HT; ht++) {
    const int head = ht * 8 + fm, hgl = h0 + head;
    float mh = Ms[head], lh = Ls[head];
    if (a.splits == 1) {
      float sink = sinks[hgl];
      float mm = max(mh, sink);
      float em = exp(mh - mm);
      float f = em / (lh * em + exp(sink - mm));
      device float* dst = out + ((size_t)qi * ATTN_H + hgl) * ATTN_D;
      for (int dt = 0; dt < KT; dt++) {
        int d = sg * DPS + dt * 8 + fn;
        auto e = o[ht][dt].thread_elements();
        float2 v = float2(e[0], e[1]) * f;
        if (d >= ATTN_D - ATTN_RD) v = attn_rot_inv(v, tab[(size_t)p * 32 + (d - (ATTN_D - ATTN_RD)) / 2]);
        *(device float2*)(dst + d) = v;
      }
    } else {
      PPart dst = part + ((size_t)split * ATTN_H + hgl) * ATTN_D;
      for (int dt = 0; dt < KT; dt++) {
        int d = sg * DPS + dt * 8 + fn;
        auto e = o[ht][dt].thread_elements();
        attn_store_f2(dst + d, float2(e[0], e[1]));
      }
      if (sg == 0 && (ln & 0x9) == 0) ml[split * ATTN_H + hgl] = float2(mh, lh);  // lanes with fn==0
    }
  }
}

#define ATTN_SPARSE_PACKED_KERNEL(NAME, HT, NSG)                                                                   \
  kernel void NAME(device const float* q [[buffer(0)]], device const half* ring [[buffer(1)]],                     \
                   device const half* chunk [[buffer(2)]], device const half* ckv [[buffer(3)]],                   \
                   device const int* topk [[buffer(4)]], device const float* sinks [[buffer(5)]],                  \
                   device const float2* tab [[buffer(6)]], device float* out [[buffer(7)]],                        \
                   device float* part [[buffer(8)]], device float2* ml [[buffer(9)]],                              \
                   constant AttnSparseArgs& a [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]],           \
                   ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],         \
                   ushort ln [[thread_index_in_simdgroup]]) {                                                      \
    threadgroup half Ks[8 * ATTN_LDK];                                                                             \
    threadgroup float Sp[NSG * 8 * HT * 16];                                                                       \
    threadgroup half Ps[8 * HT * 16];                                                                              \
    threadgroup float As[8 * HT], Ms[8 * HT], Ls[8 * HT];                                                          \
    threadgroup int vflag[16];                                                                                     \
    static_assert(sizeof(Ks) + sizeof(Sp) + sizeof(Ps) + sizeof(As) + sizeof(Ms) + sizeof(Ls) + sizeof(vflag) <=   \
                      16384,                                                                                       \
                  "packed sparse attention threadgroup SRAM must fit in <= 16,384 bytes");                         \
    attn_sparse_impl_packed<HT, NSG>(q, ring, chunk, ckv, topk, sinks, tab, out, part, ml, a, tg, t, sg, ln, Ks,   \
                                     Sp, Ps, As, vflag, Ms, Ls);                                                   \
  }
ATTN_SPARSE_PACKED_KERNEL(attn_sparse_h8_packed, 1, 4)  // 8 heads, 128 threads, 10,784 B threadgroup SRAM

#define ATTN_SPARSE_LC_PACKED_KERNEL(NAME, HT, NSG, BATCHED)                                                       \
  kernel void NAME(device const float* q [[buffer(0)]], device const half* ring [[buffer(1)]],                     \
                   device const half* chunk [[buffer(2)]], device const half* ckv [[buffer(3)]],                   \
                   device const int* topk [[buffer(4)]], device const float* sinks [[buffer(5)]],                  \
                   device const float2* tab [[buffer(6)]], device float* out [[buffer(7)]],                        \
                   coherent(device) device float* part [[buffer(8)]],                                              \
                   coherent(device) device float2* ml [[buffer(9)]],                                               \
                   constant AttnSparseArgs& a [[buffer(10)]], device atomic_uint* cnt [[buffer(11)]],              \
                   uint3 tg [[threadgroup_position_in_grid]],                                                      \
                   ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],         \
                   ushort ln [[thread_index_in_simdgroup]]) {                                                      \
    threadgroup half Ks[8 * ATTN_LDK];                                                                             \
    threadgroup float Sp[NSG * 8 * HT * 16];                                                                       \
    threadgroup half Ps[8 * HT * 16];                                                                              \
    threadgroup float As[8 * HT], Ms[8 * HT], Ls[8 * HT];                                                          \
    threadgroup int vflag[16];                                                                                     \
    threadgroup uint flag;                                                                                         \
    static_assert(sizeof(Ks) + sizeof(Sp) + sizeof(Ps) + sizeof(As) + sizeof(Ms) + sizeof(Ls) + sizeof(vflag) +    \
                      sizeof(flag) <= 16384,                                                                       \
                  "packed LC sparse attention threadgroup SRAM must fit in <= 16,384 bytes");                      \
    const int qi = (BATCHED) ? int(tg.y) : 0;                                                                      \
    const uint3 tg_impl = (BATCHED) ? uint3(tg.x, tg.z, tg.y) : tg;                                                \
    const size_t part_off = (BATCHED) ? (size_t)qi * (size_t)a.splits * ATTN_H * ATTN_D : 0;                       \
    const size_t ml_off = (BATCHED) ? (size_t)qi * (size_t)a.splits * ATTN_H : 0;                                  \
    coherent(device) device float* part_q = part + part_off;                                                       \
    coherent(device) device float2* ml_q = ml + ml_off;                                                            \
    device float* out_q = (BATCHED) ? out + (size_t)qi * ATTN_H * ATTN_D : out;                                    \
    device atomic_uint* cnt_q = (BATCHED) ? cnt + qi * 16 + tg.x : cnt + tg.x;                                     \
    attn_sparse_impl_packed<HT, NSG>(q, ring, chunk, ckv, topk, sinks, tab, out, part_q, ml_q, a, tg_impl, t, sg,  \
                                     ln, Ks, Sp, Ps, As, vflag, Ms, Ls);                                           \
    if (!attn_last_group(cnt_q, uint(a.splits), t, &flag)) return;                                                 \
    if (t < 128) {  /* outer hh loop cuts 56 live float regs down to 7 -> higher occupancy; bit-identical */       \
      constexpr int HG = 8 * HT;                                                                                   \
      const int hb = int(tg.x) * HG;                                                                               \
      for (int hh = 0; hh < HG; hh++)                                                                              \
        attn_sparse_combine_head(part_q, ml_q, sinks, tab, out_q, a.start + qi, a.splits, hb + hh, t);             \
    }                                                                                                              \
    if (t == 0) atomic_store_explicit(cnt_q, 0u, memory_order_relaxed);                                            \
  }
ATTN_SPARSE_LC_PACKED_KERNEL(attn_sparse_lc_h8_packed, 1, 4, 0)    // 8 heads, 128 threads, 10,788 B threadgroup SRAM
ATTN_SPARSE_LC_PACKED_KERNEL(attn_sparse_lc_h8_n_packed, 1, 4, 1)  // batched verify 8 heads, 128 threads, 10,788 B SRAM
