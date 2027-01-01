// MoE router: scores = sqrt(softplus(logit)); top-6 of (scores + bias); weights = score / (sum + 1e-20) * route_scale.
#include "arch_common.h"

constant constexpr uint ARCH_NEXP = 384;
constant constexpr uint ARCH_TOPK = 6;
constant constexpr uint ARCH_EPL = ARCH_NEXP / 32;   // experts per lane

struct ArchRouterParams {
  uint n_tokens;
  uint n_groups;      // fused decode: threadgroups
  float route_scale;  // 1.5
  uint pad;
};

inline float arch_log1p_pos(float y) {   // y >= 0
  if (y < 1e-2f) return y * (1.0f - y * (0.5f - y * (1.0f / 3.0f - 0.25f * y)));
  return log(1.0f + y);
}
// torch.nn.functional.softplus (beta 1, threshold 20) followed by sqrt
inline float arch_sqrt_softplus(float x) {
  float sp = x > 20.0f ? x : (x > 0.0f ? x + arch_log1p_pos(exp(-x)) : arch_log1p_pos(exp(x)));
  return sqrt(sp);
}

// One simdgroup selects the top-6 experts of one token. Ties: lowest expert id. Writes ids/weights (descending key).
template <typename PL>
inline void arch_topk6(PL logits, device const float* bias, float route_scale, ushort lane,
                       device int* ids, device float* wts) {
  float sc[ARCH_EPL], key[ARCH_EPL];
  for (uint i = 0; i < ARCH_EPL; i++) {
    uint e = lane + 32 * i;
    sc[i] = arch_sqrt_softplus(logits[e]);
    key[i] = sc[i] + bias[e];
  }
  int sel_e[ARCH_TOPK];
  float sel_w[ARCH_TOPK];
  float sum = 0.0f;
  for (uint k = 0; k < ARCH_TOPK; k++) {
    float bk = -FLT_MAX, bs = 0.0f;
    int be = 0x7fffffff;
    for (uint i = 0; i < ARCH_EPL; i++)
      if (key[i] > bk) { bk = key[i]; bs = sc[i]; be = int(lane + 32 * i); }
    float m = simd_max(bk);
    int win = simd_min(bk == m ? be : 0x7fffffff);
    for (uint i = 0; i < ARCH_EPL; i++)
      if (int(lane + 32 * i) == win) key[i] = -FLT_MAX;
    float ws = simd_shuffle(bs, ushort(win & 31));
    sel_e[k] = win;
    sel_w[k] = ws;
    sum += ws;
  }
  float inv = route_scale / (sum + 1e-20f);
  if (lane < ARCH_TOPK) {
    // registers are indexed with a uniform loop to avoid dynamic indexing
    for (uint k = 0; k < ARCH_TOPK; k++)
      if (lane == k) { ids[k] = sel_e[k]; wts[k] = sel_w[k] * inv; }
  }
}

// logits [n][384] -> ids [n][6] int32, weights [n][6]. grid: ceil(n/4) x 128 threads (one simdgroup per token).
kernel void arch_router_topk(device const float* logits [[buffer(0)]],
                             device const float* bias [[buffer(1)]],
                             device int* ids [[buffer(2)]],
                             device float* wts [[buffer(3)]],
                             constant ArchRouterParams& p [[buffer(4)]],
                             uint tg [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  uint t = tg * 4 + sg;
  if (t >= p.n_tokens) return;
  arch_topk6(logits + (ulong)t * ARCH_NEXP, bias, p.route_scale, lane, ids + t * ARCH_TOPK, wts + t * ARCH_TOPK);
}

// Same as arch_router_topk, selecting bias_vl on image-span tokens (vl_mask[t] != 0) and bias elsewhere.
kernel void arch_router_topk_vl(device const float* logits [[buffer(0)]],
                                device const float* bias [[buffer(1)]],
                                device const float* bias_vl [[buffer(2)]],
                                device const uchar* vl_mask [[buffer(3)]],
                                device int* ids [[buffer(4)]],
                                device float* wts [[buffer(5)]],
                                constant ArchRouterParams& p [[buffer(6)]],
                                uint tg [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  uint t = tg * 4 + sg;
  if (t >= p.n_tokens) return;
  device const float* b = vl_mask[t] ? bias_vl : bias;
  arch_topk6(logits + (ulong)t * ARCH_NEXP, b, p.route_scale, lane, ids + t * ARCH_TOPK, wts + t * ARCH_TOPK);
}

// Weight-load helper for fused router matvec: F32 loads float4 directly; BF16 unpacks ushort4 via left-shift by 16.
template <typename WT>
static inline float4 arch_router_load_w4(device const WT* row, uint c);
template <>
inline float4 arch_router_load_w4<float>(device const float* row, uint c) {
  return ((device const float4*)row)[c];
}
template <>
inline float4 arch_router_load_w4<ushort>(device const ushort* row, uint c) {
  return as_type<float4>(uint4(((device const ushort4*)row)[c]) << 16);
}

// Decode / speculative verify: fused matvec x[n][5120] . W[384][5120] + top-6 in one dispatch (last threadgroup selects).
// MAX_T == 1: single-token decode (n_groups divides 384, any T multiple of 32). Also writes logits [384].
// MAX_T == 8: exact multi-token verify (n <= 8, reads W once across all n tokens, requires T >= 256 / 8 simdgroups).
// WT = float (F32) or ushort (exact BF16-packed weights whose low 16 bits are all zero, halving router DRAM traffic).
template <typename WT, uint MAX_T>
kernel void arch_router_fused_impl(device const float* x [[buffer(0)]],
                                   device const WT* W [[buffer(1)]],
                                   device const float* bias [[buffer(2)]],
                                   coherent(device) device float* logits [[buffer(3)]],
                                   device int* ids [[buffer(4)]],
                                   device float* wts [[buffer(5)]],
                                   device atomic_uint* counter [[buffer(6)]],
                                   constant ArchRouterParams& p [[buffer(7)]],
                                   uint g [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_position_in_threadgroup]],
                                   ushort T [[threads_per_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup uint flag;
  const ushort nsg = T / 32;
  const uint rows = ARCH_NEXP / p.n_groups;
  device const float4* xv = (device const float4*)x;
  for (uint r = sg; r < rows; r += nsg) {
    uint e = g * rows + r;
    device const WT* wr = W + (ulong)e * ARCH_DIM;
    if constexpr (MAX_T == 1) {
      float acc = 0.0f;
      for (uint c = lane; c < ARCH_DIM / 4; c += 32) {
        acc += dot(arch_router_load_w4<WT>(wr, c), xv[c]);
      }
      acc = simd_sum(acc);
      if (lane == 0) logits[e] = acc;
    } else {
      const uint n = p.n_tokens;
      float acc[MAX_T] = {0};
      for (uint c = lane; c < ARCH_DIM / 4; c += 32) {
        float4 wv = arch_router_load_w4<WT>(wr, c);
        _Pragma("unroll") for (uint t = 0; t < MAX_T; t++)
          if (t < n) acc[t] += dot(wv, xv[(ulong)t * (ARCH_DIM / 4) + c]);
      }
      _Pragma("unroll") for (uint t = 0; t < MAX_T; t++) {
        if (t < n) {
          float v = simd_sum(acc[t]);
          if (lane == 0) logits[(ulong)t * ARCH_NEXP + e] = v;
        }
      }
    }
  }
  if (!arch_last_group(counter, p.n_groups, tid, &flag)) return;
  if constexpr (MAX_T == 1) {
    if (sg == 0) arch_topk6(logits, bias, p.route_scale, lane, ids, wts);
  } else {
    if (sg < p.n_tokens)
      arch_topk6(logits + (ulong)sg * ARCH_NEXP, bias, p.route_scale, lane, ids + sg * ARCH_TOPK, wts + sg * ARCH_TOPK);
  }
  arch_reset_counter(counter, tid);
}

template [[host_name("arch_router_fused")]] kernel void arch_router_fused_impl<float, 1>(
    device const float*, device const float*, device const float*, coherent(device) device float*, device int*,
    device float*, device atomic_uint*, constant ArchRouterParams&, uint, ushort, ushort, ushort, ushort);
template [[host_name("arch_router_fused_bf16")]] kernel void arch_router_fused_impl<ushort, 1>(
    device const float*, device const ushort*, device const float*, coherent(device) device float*, device int*,
    device float*, device atomic_uint*, constant ArchRouterParams&, uint, ushort, ushort, ushort, ushort);
template [[host_name("arch_router_fused_f32_n")]] kernel void arch_router_fused_impl<float, 8>(
    device const float*, device const float*, device const float*, coherent(device) device float*, device int*,
    device float*, device atomic_uint*, constant ArchRouterParams&, uint, ushort, ushort, ushort, ushort);
template [[host_name("arch_router_fused_bf16_n")]] kernel void arch_router_fused_impl<ushort, 8>(
    device const float*, device const ushort*, device const float*, coherent(device) device float*, device int*,
    device float*, device atomic_uint*, constant ArchRouterParams&, uint, ushort, ushort, ushort, ushort);
