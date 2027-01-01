// Hyper-connection kernels: hc_post (expand), hc_mixes (rms + F32 20480->24 projection + Sinkhorn), hc_pre (collapse)
// fused with the following RMSNorm. Layout: h [n][4][5120] F32, mix [n][24] = pre[4], post[4], comb[4][4] (comb[j][k]
// at 8 + 4j + k), fn [24][20480] F32 (GGUF hc_*_fn as stored), x [n][5120].
//
// One "step" at a sublayer boundary (see SPEC 3):
//   h_new = has_post ? post[i]*x_sub + sum_j comb[j][i]*h[j] : h          (mix_prev supplies post/comb)
//   mix_out = has_mixes ? hc_split_sinkhorn(fn . h_new * rsqrt(mean(h_new^2) + norm_eps)) : -
//   x_out = rmsnorm(sum_j pre_lag[j] * h_new[j]) * norm_w                    (pre_lag = mix_prev[0:4], lagged mixes)
#include "arch_common.h"

struct ArchHcParams {
  uint n_groups;    // decode: threadgroups in the step grid (5120 / threads_per_group)
  uint has_post;
  uint has_mixes;
  uint n_tokens;    // prefill
  float norm_eps;
  float hc_eps;
  int iters;
  uint fused;       // decode: 1 = last threadgroup runs the tail (single dispatch), 0 = separate finalize dispatch
  uint has_pre;     // 0: skip hc_pre + RMSNorm (x_out untouched), e.g. the post-only step before engram
  uint inplace;       // decode step: h_out aliases h_in; write h_out only after every simdgroup has read h_in
  uint row_splits;    // decode step: threadgroups per dim chunk, each computing 24/row_splits mix rows (h_out != h_in)
  uint has_pre16;     // prefill: 1 = write FP16 normalized x_out16 (buffer(8))
};

// ---- tail shared by the fused step and the finalize kernel (one threadgroup) ----
template <typename PPart, typename PX>
inline void arch_hc_tail(PPart part, PX x_out, device const float* norm_w,
                         device float* mix_out, device const float* scale, device const float* base,
                         constant ArchHcParams& p, ushort tid, ushort T, ushort sg, ushort lane,
                         threadgroup float* red) {
  const ushort nsg = T / 32;
  for (uint v = sg; v < 26; v += nsg) {   // fixed-order parallel reduction of the per-group partials
    float s = 0.0f;
    for (uint k = lane; k < p.n_groups; k += 32) s += part[k * ARCH_PART_STRIDE + v];
    s = simd_sum(s);
    if (lane == 0) red[v] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rstd_h = rsqrt(red[24] / float(ARCH_HCD) + p.norm_eps);
  float rstd_x = rsqrt(red[25] / float(ARCH_DIM) + p.norm_eps);
  if (p.has_mixes && sg == 0) arch_hc_split(red, rstd_h, mix_out, scale, base, lane, p.iters, p.hc_eps, lane < 16);
  if (p.has_pre) {
    device const float4* nw4 = (device const float4*)norm_w;
    for (uint d4 = tid; d4 < ARCH_DIM / 4; d4 += T) {
      float4 v = ((coherent(device) device float4*)x_out)[d4];
      ((coherent(device) device float4*)x_out)[d4] = v * rstd_x * nw4[d4];
    }
  }
}

// Decode step body shared by arch_hc_step (single-token) and arch_hc_step_n (multi-token exact verify).
// Every simdgroup recomputes h_new for the whole chunk in registers (cheap) so its fn loads have no barrier in
// front of them; simdgroup 0 also writes h_out / x_out and the sums. Buffers must be 16-byte aligned.
template <bool CheckFused>
inline void arch_hc_step_body(device const float* h_in,
                              device float* h_out,
                              device const float* x_sub,
                              device const float* mix_prev,
                              device const float* fn,
                              device const float* scale,
                              device const float* base,
                              device const float* norm_w,
                              coherent(device) device float* x_out,
                              device float* mix_out,
                              coherent(device) device float* part,
                              device atomic_uint* counter,
                              constant ArchHcParams& p,
                              uint tgi,
                              ushort tid,
                              ushort T,
                              ushort sg,
                              ushort lane,
                              threadgroup float* red,
                              threadgroup uint* flag) {
  const ushort nsg = T / 32;
  // row_splits > 1: threadgroup tgi = dim chunk g, split sp; split sp computes mix rows [r0, r1) of the chunk (each row's
  // partial is the same arithmetic as with one threadgroup per chunk); split 0 also does h_out / x_out / the sums.
  const uint S = max(1u, p.row_splits), g = tgi / S, sp = tgi - g * S;
  const uint r0 = sp * ARCH_MIX / S, r1 = (sp + 1) * ARCH_MIX / S;
  const bool main_split = sp == 0;
  const uint nv = (ARCH_DIM / 4) / p.n_groups;  // float4 per dim-chunk (decoupled from T so partials stay bit-identical)
  const uint d0v = g * nv;                      // chunk start in float4 units
  float pre[4], post[4], comb[16];
  for (uint i = 0; i < 4; i++) { pre[i] = mix_prev[i]; post[i] = mix_prev[4 + i]; }
  for (uint i = 0; i < 16; i++) comb[i] = mix_prev[8 + i];
  device const float4* h4 = (device const float4*)h_in;
  device const float4* x4 = (device const float4*)x_sub;
  device const float4* f4 = (device const float4*)fn;
  constexpr uint MAXQ = 6;               // rows per simdgroup <= 24 / 4
  float acc[MAXQ] = {0, 0, 0, 0, 0, 0};
  float ssh = 0.0f, ssx = 0.0f;
  for (uint c = lane; c < nv; c += 32) {
    const uint dv = d0v + c;
    float4 hn[4];
    for (uint j = 0; j < 4; j++) hn[j] = h4[j * (ARCH_DIM / 4) + dv];
    if (p.has_post) {
      float4 xs = x4[dv];
      float4 r[4];
      for (uint i = 0; i < 4; i++) {
        float4 a = post[i] * xs;
        for (uint j = 0; j < 4; j++) a += comb[4 * j + i] * hn[j];
        r[i] = a;
      }
      for (uint i = 0; i < 4; i++) hn[i] = r[i];
    }
    if (p.has_mixes) {
      for (uint q = 0; q < MAXQ; q++) {
        uint r = r0 + sg + q * nsg;
        if (r >= r1) break;
        float a = 0.0f;
        for (uint j = 0; j < 4; j++) a += dot(f4[r * (ARCH_HCD / 4) + j * (ARCH_DIM / 4) + dv], hn[j]);
        acc[q] += a;
      }
    }
    if (sg == 0 && main_split) {
      if (p.has_post && !p.inplace)
        for (uint i = 0; i < 4; i++) ((device float4*)h_out)[i * (ARCH_DIM / 4) + dv] = hn[i];
      float4 xp = pre[0] * hn[0] + pre[1] * hn[1] + pre[2] * hn[2] + pre[3] * hn[3];
      if (p.has_pre) ((coherent(device) device float4*)x_out)[dv] = xp;
      ssh += dot(hn[0], hn[0]) + dot(hn[1], hn[1]) + dot(hn[2], hn[2]) + dot(hn[3], hn[3]);
      ssx += dot(xp, xp);
    }
  }
  // h_out may alias h_in (decode updates h in place) and every simdgroup reads all of h_in above: simdgroup 0
  // must not overwrite an element before the others have read it. Wait for all simdgroups, then simdgroup 0
  // recomputes h_new (same arithmetic -> same values) and stores it.
  if (p.has_post && p.inplace) {
    threadgroup_barrier(mem_flags::mem_none);
    if (sg == 0 && main_split)
      for (uint c = lane; c < nv; c += 32) {
        const uint dv = d0v + c;
        float4 hn[4];
        for (uint j = 0; j < 4; j++) hn[j] = h4[j * (ARCH_DIM / 4) + dv];
        float4 xs = x4[dv];
        for (uint i = 0; i < 4; i++) {
          float4 a = post[i] * xs;
          for (uint j = 0; j < 4; j++) a += comb[4 * j + i] * hn[j];
          ((device float4*)h_out)[i * (ARCH_DIM / 4) + dv] = a;
        }
      }
  }
  if (p.has_mixes) {
    for (uint q = 0; q < MAXQ; q++) {
      uint r = r0 + sg + q * nsg;
      if (r >= r1) break;
      float v = simd_sum(acc[q]);
      if (lane == 0) part[g * ARCH_PART_STRIDE + r] = v;
    }
  }
  if (sg == 0 && main_split) {
    ssh = simd_sum(ssh);
    ssx = simd_sum(ssx);
    if (lane == 0) { part[g * ARCH_PART_STRIDE + 24] = ssh; part[g * ARCH_PART_STRIDE + 25] = ssx; }
  }
  if constexpr (CheckFused) {
    if (!p.fused) return;
  }
  if (!arch_last_group(counter, p.n_groups * S, tid, flag)) return;
  arch_hc_tail(part, x_out, norm_w, mix_out, scale, base, p, tid, T, sg, lane, red);
  arch_reset_counter(counter, tid);
}

// Decode step: grid = 5120 / T threadgroups (T in {128, 256, 512, 1024}); group g owns dims [g*T, g*T + T).
kernel void arch_hc_step(device const float* h_in [[buffer(0)]],
                         device float* h_out [[buffer(1)]],
                         device const float* x_sub [[buffer(2)]],
                         device const float* mix_prev [[buffer(3)]],
                         device const float* fn [[buffer(4)]],
                         device const float* scale [[buffer(5)]],
                         device const float* base [[buffer(6)]],
                         device const float* norm_w [[buffer(7)]],
                         coherent(device) device float* x_out [[buffer(8)]],
                         device float* mix_out [[buffer(9)]],
                         coherent(device) device float* part [[buffer(10)]],
                         device atomic_uint* counter [[buffer(11)]],
                         constant ArchHcParams& p [[buffer(12)]],
                         uint tgi [[threadgroup_position_in_grid]],
                         ushort tid [[thread_position_in_threadgroup]],
                         ushort T [[threads_per_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[32];
  threadgroup uint flag;
  arch_hc_step_body<true>(h_in, h_out, x_sub, mix_prev, fn, scale, base, norm_w, x_out, mix_out, part, counter, p,
                          tgi, tid, T, sg, lane, red, &flag);
}

// Split-mode tail: one threadgroup (any size >= 32), after arch_hc_step with fused = 0 and a barrier.
kernel void arch_hc_step_finalize(device const float* part [[buffer(0)]],
                                  device float* x_out [[buffer(1)]],
                                  device const float* norm_w [[buffer(2)]],
                                  device float* mix_out [[buffer(3)]],
                                  device const float* scale [[buffer(4)]],
                                  device const float* base [[buffer(5)]],
                                  constant ArchHcParams& p [[buffer(6)]],
                                  ushort tid [[thread_position_in_threadgroup]],
                                  ushort T [[threads_per_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[32];
  arch_hc_tail(part, x_out, norm_w, mix_out, scale, base, p, tid, T, sg, lane, red);
}

// Exact multi-token decode step (n <= 8): 2D grid (n_groups * S, n, 1), bit-identical to n calls of arch_hc_step.
// p.fused bit 1 = broadcast mix_prev (layer 0 shared identity mix across all n tokens).
kernel void arch_hc_step_n(device const float* h_in [[buffer(0)]],
                           device float* h_out [[buffer(1)]],
                           device const float* x_sub [[buffer(2)]],
                           device const float* mix_prev [[buffer(3)]],
                           device const float* fn [[buffer(4)]],
                           device const float* scale [[buffer(5)]],
                           device const float* base [[buffer(6)]],
                           device const float* norm_w [[buffer(7)]],
                           coherent(device) device float* x_out [[buffer(8)]],
                           device float* mix_out [[buffer(9)]],
                           coherent(device) device float* part [[buffer(10)]],
                           device atomic_uint* counter [[buffer(11)]],
                           constant ArchHcParams& p [[buffer(12)]],
                           uint tg_flat [[threadgroup_position_in_grid]],
                           ushort tid [[thread_position_in_threadgroup]],
                           ushort T [[threads_per_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  // Co-schedule all n tokens on the same dim/row chunk tgi so the 1.97 MB F32 fn matrix stays hot in L2 (n-fold less DRAM!)
  const uint tok = tg_flat % p.n_tokens;
  const uint tgi = tg_flat / p.n_tokens;
  const bool bcast_mix = (p.fused & 2u) != 0;
  h_in += (ulong)tok * ARCH_HCD;
  h_out += (ulong)tok * ARCH_HCD;
  x_sub += (ulong)tok * ARCH_DIM;
  if (!bcast_mix) mix_prev += (ulong)tok * ARCH_MIX;
  x_out += (ulong)tok * ARCH_DIM;
  mix_out += (ulong)tok * ARCH_MIX;
  part += (ulong)tok * p.n_groups * ARCH_PART_STRIDE;
  counter += tok;

  threadgroup float red[32];
  threadgroup uint flag;
  arch_hc_step_body<false>(h_in, h_out, x_sub, mix_prev, fn, scale, base, norm_w, x_out, mix_out, part, counter, p,
                           tgi, tid, T, sg, lane, red, &flag);
}

// Prefill step part 1 body shared by arch_hc_post_pre_n (F16Out = false) and arch_hc_post_pre_n_f16 (F16Out = true).
// hc_post (optional) + hc_pre + RMSNorm; writes rstd_h[t] = rsqrt(mean(h_new^2) + eps) for the mixes kernel.
// h_out may alias h_in. Gating xp_reg[16] and x_out16 behind `if constexpr (F16Out)` keeps zero xp_reg[16]
// register-pressure overhead on the default FP32 path.
template <bool F16Out>
inline void arch_hc_post_pre_n_body(device const float* h_in,
                                    device float* h_out,
                                    device const float* x_sub,
                                    device const float* mix_prev,
                                    device const float* norm_w,
                                    device float* x_out,
                                    device float* rstd_h,
                                    constant ArchHcParams& p,
                                    device half* x_out16,
                                    uint t,
                                    ushort tid,
                                    ushort T,
                                    ushort sg,
                                    ushort lane,
                                    threadgroup float* scratch) {
  const ushort nsg = T / 32;
  device const float* hi = h_in + (ulong)t * ARCH_HCD;
  device float* ho = h_out + (ulong)t * ARCH_HCD;
  device const float* mp = mix_prev + (ulong)t * ARCH_MIX;
  device float* xo = x_out + (ulong)t * ARCH_DIM;
  float pre[4], post[4], comb[16];
  for (uint i = 0; i < 4; i++) { pre[i] = mp[i]; post[i] = mp[4 + i]; }
  for (uint i = 0; i < 16; i++) comb[i] = mp[8 + i];
  float xp_reg[F16Out ? 16 : 1];  // ARCH_DIM (5120) / T (512) == 10 <= 16
  float ssh = 0.0f, ssx = 0.0f;
  uint k = 0;
  for (uint d = tid; d < ARCH_DIM; d += T) {
    float hn[4];
    for (uint j = 0; j < 4; j++) hn[j] = hi[j * ARCH_DIM + d];
    if (p.has_post) {
      float xs = x_sub[(ulong)t * ARCH_DIM + d];
      float r[4];
      for (uint i = 0; i < 4; i++) {
        float acc = post[i] * xs;
        for (uint j = 0; j < 4; j++) acc += comb[4 * j + i] * hn[j];
        r[i] = acc;
      }
      for (uint i = 0; i < 4; i++) { hn[i] = r[i]; ho[i * ARCH_DIM + d] = r[i]; }
    }
    float xp = pre[0] * hn[0] + pre[1] * hn[1] + pre[2] * hn[2] + pre[3] * hn[3];
    if constexpr (F16Out) {
      if (k < 16) xp_reg[k] = xp;
      else if (p.has_pre) xo[d] = xp;
      k++;
    } else {
      if (p.has_pre) xo[d] = xp;
    }
    ssh += hn[0] * hn[0] + hn[1] * hn[1] + hn[2] * hn[2] + hn[3] * hn[3];
    ssx += xp * xp;
  }
  ssh = arch_tg_sum(ssh, scratch, sg, lane, nsg);
  ssx = arch_tg_sum(ssx, scratch, sg, lane, nsg);
  float rx = rsqrt(ssx / float(ARCH_DIM) + p.norm_eps);
  if (tid == 0) rstd_h[t] = rsqrt(ssh / float(ARCH_HCD) + p.norm_eps);
  if constexpr (F16Out) {
    if (p.has_pre || p.has_pre16) {
      device half* xo16 = x_out16 + (ulong)t * ARCH_DIM;
      k = 0;
      for (uint d = tid; d < ARCH_DIM; d += T, k++) {
        float v = (k < 16 ? xp_reg[k] : xo[d]) * rx * norm_w[d];
        if (p.has_pre) xo[d] = v;
        if (p.has_pre16) xo16[d] = half(v);
      }
    }
  } else {
    (void)x_out16;
    (void)xp_reg;
    (void)k;
    if (p.has_pre)
      for (uint d = tid; d < ARCH_DIM; d += T) xo[d] = xo[d] * rx * norm_w[d];
  }
}

// Prefill step part 1: one threadgroup per token. hc_post (optional) + hc_pre + RMSNorm; writes rstd_h[t] =
// rsqrt(mean(h_new^2) + eps) for the mixes kernel. h_out may alias h_in.
kernel void arch_hc_post_pre_n(device const float* h_in [[buffer(0)]],
                               device float* h_out [[buffer(1)]],
                               device const float* x_sub [[buffer(2)]],
                               device const float* mix_prev [[buffer(3)]],
                               device const float* norm_w [[buffer(4)]],
                               device float* x_out [[buffer(5)]],
                               device float* rstd_h [[buffer(6)]],
                               constant ArchHcParams& p [[buffer(7)]],
                               uint t [[threadgroup_position_in_grid]],
                               ushort tid [[thread_position_in_threadgroup]],
                               ushort T [[threads_per_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[32];
  arch_hc_post_pre_n_body<false>(h_in, h_out, x_sub, mix_prev, norm_w, x_out, rstd_h, p, nullptr, t, tid, T, sg, lane,
                                 scratch);
}

// Opt-in fused FP16 variant of arch_hc_post_pre_n (dispatched only when x_out16 is requested under MACSEEK_PF_FUSE).
// Isolated from arch_hc_post_pre_n via F16Out = true so the default path incurs zero xp_reg[16] register-pressure overhead.
kernel void arch_hc_post_pre_n_f16(device const float* h_in [[buffer(0)]],
                                   device float* h_out [[buffer(1)]],
                                   device const float* x_sub [[buffer(2)]],
                                   device const float* mix_prev [[buffer(3)]],
                                   device const float* norm_w [[buffer(4)]],
                                   device float* x_out [[buffer(5)]],
                                   device float* rstd_h [[buffer(6)]],
                                   constant ArchHcParams& p [[buffer(7)]],
                                   device half* x_out16 [[buffer(8)]],
                                   uint t [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_position_in_threadgroup]],
                                   ushort T [[threads_per_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[32];
  arch_hc_post_pre_n_body<true>(h_in, h_out, x_sub, mix_prev, norm_w, x_out, rstd_h, p, x_out16, t, tid, T, sg, lane,
                                scratch);
}

// Prefill mixes, simdgroup-matrix GEMM [n x 20480] . fn^T [20480 x 24] with the Sinkhorn epilogue.
// One threadgroup = TOK = 8*NA tokens x 24 rows, KS simdgroups split K (reduced through threadgroup memory).
// Requires n >= TOK: the last tile is shifted back to [n-TOK, n) and only writes its new tokens.
template <uint NA, uint KS>
inline void arch_hc_mixes_mma_body(device const float* h, device const float* fn, device const float* scale,
                                   device const float* base, device const float* rstd_h, device float* mix_out,
                                   constant ArchHcParams& p, uint tile, ushort sg, ushort lane, threadgroup float* tg) {
  constexpr uint TOK = 8 * NA;
  const uint n = p.n_tokens;
  const uint wfrom = tile * TOK;
  const uint t0 = (wfrom + TOK > n) ? n - TOK : wfrom;
  simdgroup_float8x8 acc[NA][3];
  for (uint a = 0; a < NA; a++)
    for (uint r = 0; r < 3; r++) acc[a][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const uint kb = sg * (ARCH_HCD / KS), ke = kb + ARCH_HCD / KS;
  device const float* hp = h + (ulong)t0 * ARCH_HCD;
  for (uint k = kb; k < ke; k += 8) {
    simdgroup_float8x8 b0, b1, b2;
    simdgroup_load(b0, fn + 0 * 8 * ARCH_HCD + k, ARCH_HCD, ulong2(0, 0), true);
    simdgroup_load(b1, fn + 1 * 8 * ARCH_HCD + k, ARCH_HCD, ulong2(0, 0), true);
    simdgroup_load(b2, fn + 2 * 8 * ARCH_HCD + k, ARCH_HCD, ulong2(0, 0), true);
    for (uint a = 0; a < NA; a++) {
      simdgroup_float8x8 am;
      simdgroup_load(am, hp + (ulong)a * 8 * ARCH_HCD + k, ARCH_HCD);
      simdgroup_multiply_accumulate(acc[a][0], am, b0, acc[a][0]);
      simdgroup_multiply_accumulate(acc[a][1], am, b1, acc[a][1]);
      simdgroup_multiply_accumulate(acc[a][2], am, b2, acc[a][2]);
    }
  }
  threadgroup float* my = tg + sg * TOK * 24;
  for (uint a = 0; a < NA; a++)
    for (uint r = 0; r < 3; r++) simdgroup_store(acc[a][r], my + a * 8 * 24 + r * 8, 24);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = sg * 32 + lane; i < TOK * 24; i += KS * 32) {
    float v = tg[i];
    for (uint q = 1; q < KS; q++) v += tg[q * TOK * 24 + i];
    tg[i] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint pair = sg; pair < TOK / 2; pair += KS) {
    const uint lt = pair * 2 + (lane >> 4);
    const uint t = t0 + lt;
    arch_hc_split(tg + lt * 24, rstd_h[t], mix_out + (ulong)t * ARCH_MIX, scale, base, lane, p.iters, p.hc_eps,
                  t >= wfrom);
  }
}

// 8 tokens / threadgroup, 4 simdgroups (128 threads). n >= 8.
kernel void arch_hc_mixes_mma(device const float* h [[buffer(0)]], device const float* fn [[buffer(1)]],
                              device const float* scale [[buffer(2)]], device const float* base [[buffer(3)]],
                              device const float* rstd_h [[buffer(4)]], device float* mix_out [[buffer(5)]],
                              constant ArchHcParams& p [[buffer(6)]], uint tile [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg[4 * 8 * 24];
  arch_hc_mixes_mma_body<1, 4>(h, fn, scale, base, rstd_h, mix_out, p, tile, sg, lane, tg);
}

// 32 tokens / threadgroup, 8 simdgroups (256 threads). n >= 32.
kernel void arch_hc_mixes_mma32(device const float* h [[buffer(0)]], device const float* fn [[buffer(1)]],
                                device const float* scale [[buffer(2)]], device const float* base [[buffer(3)]],
                                device const float* rstd_h [[buffer(4)]], device float* mix_out [[buffer(5)]],
                                constant ArchHcParams& p [[buffer(6)]], uint tile [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg[8 * 32 * 24];
  arch_hc_mixes_mma_body<4, 8>(h, fn, scale, base, rstd_h, mix_out, p, tile, sg, lane, tg);
}

// Mixes, one threadgroup (256 threads) per token: any n (fallback / small n / decode split path).
kernel void arch_hc_mixes_rows(device const float* h [[buffer(0)]],
                               device const float* fn [[buffer(1)]],
                               device const float* scale [[buffer(2)]],
                               device const float* base [[buffer(3)]],
                               device const float* rstd_h [[buffer(4)]],
                               device float* mix_out [[buffer(5)]],
                               constant ArchHcParams& p [[buffer(6)]],
                               uint t [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort T [[threads_per_threadgroup]]) {
  threadgroup float raw[24];
  const ushort nsg = T / 32;
  device const float4* hv = (device const float4*)(h + (ulong)t * ARCH_HCD);
  for (uint r = sg; r < ARCH_MIX; r += nsg) {
    device const float4* fr = (device const float4*)(fn + r * ARCH_HCD);
    float acc = 0.0f;
    for (uint c = lane; c < ARCH_HCD / 4; c += 32) acc += dot(fr[c], hv[c]);
    acc = simd_sum(acc);
    if (lane == 0) raw[r] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) arch_hc_split(raw, rstd_h[t], mix_out + (ulong)t * ARCH_MIX, scale, base, lane, p.iters, p.hc_eps,
                             lane < 16);
}
