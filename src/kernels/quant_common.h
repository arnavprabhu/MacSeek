// Shared Metal helpers for the quant module (all kernels prefixed q_).
#pragma once
#include "common.h"
#include "quant_grids.h"

// half-valued tables (16-byte aligned so one entry = one uint4 load)
constant uint q_iq1s_gridh[8192] __attribute__((aligned(16))) = {Q_IQ1S_GRID_HALF_VALUES};
constant uint q_iq2xxs_gridh[1024] __attribute__((aligned(16))) = {Q_IQ2XXS_GRID_HALF_VALUES};
constant uint q_iq2xs_gridh[2048] __attribute__((aligned(16))) = {Q_IQ2XS_GRID_HALF_VALUES};
constant uint q_iq2s_gridh[4096] __attribute__((aligned(16))) = {Q_IQ2S_GRID_HALF_VALUES};
constant uint q_iq3xxs_gridh[512] __attribute__((aligned(16))) = {Q_IQ3XXS_GRID_HALF_VALUES};
constant uint q_iq3s_gridh[1024] __attribute__((aligned(16))) = {Q_IQ3S_GRID_HALF_VALUES};
constant uint q_iq2_signh[512] __attribute__((aligned(16))) = {Q_IQ2_SIGNH_VALUES};
constant uint q_q1_0_gridh[1024] __attribute__((aligned(16))) = {Q_Q1_0_GRID_HALF_VALUES};
// MXFP4 4-bit E2M1 magnitude*2 LUT (nibble 8 maps to +0.0f for 0-ULP parity with QB_MXFP4::fp4_val).
constant float q_mxfp4_lut[16] __attribute__((aligned(16))) = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};
static inline uint4 q_tbl4(constant uint* t, uint i) { return ((constant uint4*)t)[i]; }
static inline uint2 q_tbl2(constant uint* t, uint i) { return ((constant uint2*)t)[i]; }

// ---- unaligned-safe loads: GGUF blocks are only 2-byte aligned (34/50/66/176/210-byte blocks) ----
static inline uint q_ld32(device const uchar* p) {
  device const ushort* s = (device const ushort*)p;
  return uint(s[0]) | (uint(s[1]) << 16);
}
static inline ushort q_ld16(device const uchar* p) { return *(device const ushort*)p; }
static inline float q_ldh(device const uchar* p) { return float(*(device const half*)p); }
static inline float4 q_u8x4(uint v) { return float4(as_type<uchar4>(v)); }
static inline float4 q_i8x4(uint v) { return float4(as_type<char4>(v)); }

// Q5_K / Q4_K 6-bit scale + min unpack (sub-block j in 0..7) from the 12 scale bytes
static inline void q_scale_min_k4(int j, device const uchar* q, thread float& d, thread float& m) {
  if (j < 4) { d = float(q[j] & 63); m = float(q[j + 4] & 63); }
  else { d = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)); m = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4)); }
}

// Shared IQ2/IQ3/Q1_0 helpers: sign-bit XOR on half4, 32-element activation loads, and tree reductions.
static inline half4 q_sign_half4(uint2 g, ushort s, ushort4 sh) {
  return as_type<half4>(as_type<ushort4>(g) ^ ((ushort4(s) << sh) & ushort4(0x8000u)));
}
static inline void q_load_x32(device const float* xb, ushort sub, thread float4* xr) {
  device const float4* p = (device const float4*)(xb + 32 * sub);
  for (int k = 0; k < 8; k++) xr[k] = p[k];
}
static inline void q_load_x32_tg(threadgroup const float* xb, ushort sub, thread float4* xr) {
  threadgroup const float4* p = (threadgroup const float4*)(xb + 32 * sub);
  for (int k = 0; k < 8; k++) xr[k] = p[k];
}
static inline float q_dot4_tree(thread const half4* h, thread const float4* xr) {
  const float d0 = metal::dot(float4(h[0]), xr[0]);
  const float d1 = metal::dot(float4(h[1]), xr[1]);
  const float d2 = metal::dot(float4(h[2]), xr[2]);
  const float d3 = metal::dot(float4(h[3]), xr[3]);
  {
    #pragma clang fp reassociate(off)
    return (d0 + d1) + (d2 + d3);
  }
}
static inline float q_dot8_tree(thread const half4* h, thread const float4* xr) {
  const float sum0 = q_dot4_tree(h, xr);
  const float sum1 = q_dot4_tree(h + 4, xr + 4);
  {
    #pragma clang fp reassociate(off)
    return sum0 + sum1;
  }
}

// Arguments shared by the matvec family (decode n=1 and verify n<=16).
struct QMvArgs {
  uint rows;            // total output rows
  uint cols;            // input elements per row
  uint row_bytes;       // bytes per weight row
  uint rows_per_group;  // block-diagonal: rows in each group (== rows when groups == 1)
  uint x_group_stride;  // elements between the inputs of consecutive groups
  uint accumulate;      // y += W x instead of y = W x
  uint ksplit;          // simdgroups splitting K inside a threadgroup
  uint n;               // number of activation columns (matvec_n)
  uint x_stride;        // elements between activation columns
  uint y_stride;        // elements between output columns
};
