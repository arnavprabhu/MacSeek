// Regression test for non-BF16 (Q8_0 / F16 / F32) blk.*.indexer.attn_k.weight normalization at >512-token context:
//   1. Exact BF16 conversion parity for F32, F16, and Q8_0 [128, 512] tensors
//   2. Long-context (N = 1536 > kTopk = 512) sparse-attention indexer top-512 retrieval test on Layer 20 (ratio = 1),
//      verifying that normalized Q8_0 indexer.attn_k retrieves implanted high-salience "needle" tokens outside the
//      128-token sliding window and matches reference BF16 top-512 selection.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>

#include "core/metal.hpp"
#include "kernels/attn.hpp"
#include "model/ds41.hpp"

using namespace ms;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::abort();                                                                      \
    }                                                                                    \
  } while (0)

namespace {

uint16_t f32_to_bf16(float f) {
  uint32_t u = std::bit_cast<uint32_t>(f);
  if ((u & 0x7FFFFFFFu) <= 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

float bf16_to_f32(uint16_t b) {
  return std::bit_cast<float>((uint32_t)b << 16);
}

void quantize_q8_0_row(const float* src, uint8_t* dst, int cols) {
  for (int b = 0; b < cols / 32; b++) {
    const float* x = src + b * 32;
    float amax = 0.f;
    for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(x[i]));
    float d = amax / 127.0f;
    _Float16 dh = (_Float16)d;
    float d_eff = (float)dh;
    float id = d_eff != 0.f ? 1.0f / d_eff : 0.f;
    uint8_t* blk = dst + b * 34;
    memcpy(blk, &dh, 2);
    int8_t* qs = (int8_t*)(blk + 2);
    for (int i = 0; i < 32; i++) {
      int q = (int)std::lround(x[i] * id);
      qs[i] = (int8_t)std::clamp(q, -127, 127);
    }
  }
}

}  // namespace

int main() {
  constexpr int R = 128, C = 512, NEL = R * C;
  uint64_t seed = 20261219ull;
  auto next_f = [&](float scale) {
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    return ((float)(int32_t)(seed >> 32) / 2147483648.0f) * scale;
  };

  std::vector<float> w_f32(NEL);
  std::vector<uint16_t> w_bf16_ref(NEL);
  std::vector<_Float16> w_f16(NEL);
  std::vector<uint8_t> w_q8((size_t)R * (C / 32) * 34);
  for (int i = 0; i < NEL; i++) {
    w_f32[i] = next_f(0.25f);
    w_bf16_ref[i] = f32_to_bf16(w_f32[i]);
    w_f16[i] = (_Float16)w_f32[i];
  }
  for (int r = 0; r < R; r++) {
    quantize_q8_0_row(w_f32.data() + r * C, w_q8.data() + (size_t)r * (C / 32) * 34, C);
  }

  // 1. Unit test normalize_idx_k_bf16 across BF16, F32, F16, and Q8_0
  {
    std::vector<uint16_t> out(NEL);
    ds41::normalize_idx_k_bf16(q::QType::BF16, w_bf16_ref.data(), out.data());
    CHECK(memcmp(out.data(), w_bf16_ref.data(), NEL * 2) == 0);

    ds41::normalize_idx_k_bf16(q::QType::F32, w_f32.data(), out.data());
    CHECK(memcmp(out.data(), w_bf16_ref.data(), NEL * 2) == 0);

    ds41::normalize_idx_k_bf16(q::QType::F16, w_f16.data(), out.data());
    for (int i = 0; i < NEL; i++) {
      CHECK(std::fabs(bf16_to_f32(out[i]) - (float)w_f16[i]) <= 2e-3f);
    }

    ds41::normalize_idx_k_bf16(q::QType::Q8_0, w_q8.data(), out.data());
    double dot = 0, na = 0, nb = 0, max_err = 0;
    for (int i = 0; i < NEL; i++) {
      double a = bf16_to_f32(out[i]), b = w_f32[i];
      dot += a * b; na += a * a; nb += b * b;
      max_err = std::max(max_err, std::fabs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    printf("test_idx_k_quant: Q8_0 -> BF16 dequant parity: cos=%.8f max_err=%.2e\n", cos_sim, max_err);
    CHECK(cos_sim > 0.9999);
    CHECK(max_err < 3e-3);
  }

  // 2. Long-context (N = 1536 > kTopk = 512) sparse-attention needle selection on Layer 20
  {
    constexpr int N = 1536, L = 20, kNeedlePos = 420;  // well outside 128-token local window at pos = 1536
    auto& d = Device::get();
    attn::Options ao;
    ao.max_pos = 4096;
    ao.max_chunk = 2048;
    attn::State st_ref, st_q8;
    attn::init(st_ref, ao);
    attn::init(st_q8, ao);

    Buffer b_ckv = d.alloc((size_t)N * 512 * 4, "test.ckv", true);
    Buffer b_cnorm = d.alloc(512 * 4, "test.cnorm", true);
    Buffer b_knorm = d.alloc(128 * 4, "test.knorm", true);
    Buffer b_wk_ref = d.alloc(NEL * 2, "test.wk_ref", true);
    Buffer b_wk_q8  = d.alloc(NEL * 2, "test.wk_q8", true);
    Buffer b_iq = d.alloc(32 * 128 * 4, "test.iq", true);
    Buffer b_iw = d.alloc(32 * 4, "test.iw", true);

    float* ckv = (float*)b_ckv.cpu();
    for (size_t i = 0; i < (size_t)N * 512; i++) ckv[i] = next_f(0.3f);
    // Implant a distinct signal vector at position kNeedlePos (= 420)
    std::vector<float> needle_dir(512);
    for (int j = 0; j < 512; j++) {
      needle_dir[j] = (j % 2 == 0) ? 1.5f : -1.5f;
      ckv[(size_t)kNeedlePos * 512 + j] = needle_dir[j];
    }
    for (int j = 0; j < 512; j++) ((float*)b_cnorm.cpu())[j] = 1.0f;
    for (int j = 0; j < 128; j++) ((float*)b_knorm.cpu())[j] = 1.0f;
    memcpy(b_wk_ref.cpu(), w_bf16_ref.data(), NEL * 2);
    ds41::normalize_idx_k_bf16(q::QType::Q8_0, w_q8.data(), (uint16_t*)b_wk_q8.cpu());

    // Compress all 1536 positions into both states
    {
      Enc e;
      attn::LayerIO io_ref; io_ref.layer = L; io_ref.c_kv = b_ckv; io_ref.c_norm = b_cnorm;
      io_ref.idx_wk = b_wk_ref; io_ref.idx_knorm = b_knorm;
      attn::encode_compress(e, st_ref, L, io_ref, 0, N);

      attn::LayerIO io_q8 = io_ref; io_q8.idx_wk = b_wk_q8;
      attn::encode_compress(e, st_q8, L, io_q8, 0, N);
      e.wait();
    }

    // Build a query aligned with the compressed index key of kNeedlePos at decode pos = N
    const _Float16* ik_ref = (const _Float16*)st_ref.ikey[3].cpu();
    float* iq = (float*)b_iq.cpu();
    float* iw = (float*)b_iw.cpu();
    // Apply inverse RoPE at kNeedlePos / pos=N isn't even needed for non-rotary dims 64..127 (kRD = 64, dims 64..127 are unrotated!)
    for (int h = 0; h < 32; h++) {
      iw[h] = 1.0f;
      for (int c = 0; c < 64; c++) iq[h * 128 + c] = 0.0f;
      for (int c = 64; c < 128; c++) iq[h * 128 + c] = (float)ik_ref[(size_t)kNeedlePos * 128 + c] * 4.0f;
    }

    {
      Enc e;
      attn::encode_index_decode(e, st_ref, L, b_iq, b_iw, N);
      attn::encode_index_decode(e, st_q8, L, b_iq, b_iw, N);
      e.wait();
    }

    const int* tk_ref = (const int*)st_ref.topk.cpu();
    const int* tk_q8  = (const int*)st_q8.topk.cpu();
    std::unordered_set<int> set_ref(tk_ref, tk_ref + attn::kTopk);
    bool ref_has_needle = set_ref.count(kNeedlePos) > 0;
    bool q8_has_needle = false;
    int overlap = 0;
    for (int i = 0; i < attn::kTopk; i++) {
      if (tk_q8[i] == kNeedlePos) q8_has_needle = true;
      if (set_ref.count(tk_q8[i])) overlap++;
    }
    double overlap_pct = 100.0 * overlap / attn::kTopk;
    printf("test_idx_k_quant: >512-tok sparse top-512 @ N=%d: needle(%d) ref=%d q8=%d, top-512 overlap=%d/512 (%.1f%%)\n",
           N, kNeedlePos, (int)ref_has_needle, (int)q8_has_needle, overlap, overlap_pct);
    CHECK(ref_has_needle && q8_has_needle);
    CHECK(overlap >= 490);  // >= 95.7% exact top-512 set agreement on random near-tie background

    d.release(b_ckv); d.release(b_cnorm); d.release(b_knorm);
    d.release(b_wk_ref); d.release(b_wk_q8); d.release(b_iq); d.release(b_iw);
  }
  return 0;
}
