// Portable CPU reference tests for prefill strided FP16 outputs, fused FP16 RMSNorm/HC,
// shared FFN router FP16 conversion, MoE first-group overwrite (with sparse empty tokens),
// and MACSEEK_PF_FUSE* environment flag gating.
// Runs on Linux and macOS under -DMACSEEK_BUILD_METAL=OFF via `ctest -L cpu`.
#include "model/prefill_fuse.hpp"
#include "ref/arch_ref.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace {

int g_fails = 0;
#define CHECK(cond, ...)                                                                        \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      g_fails++;                                                                                \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                      \
      fprintf(stderr, __VA_ARGS__);                                                             \
      fprintf(stderr, "\n");                                                                    \
    }                                                                                           \
  } while (0)

struct SplitMix64 {
  uint64_t s;
  explicit SplitMix64(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  float f32(float lo = -2.0f, float hi = 2.0f) {
    double u = (double)(next() >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + (hi - lo) * u);
  }
};

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* val) : name_(name) {
    if (const char* cur = getenv(name)) prev_ = std::string(cur);
    if (val) setenv(name, val, 1);
    else unsetenv(name);
  }
  ~ScopedEnv() {
    if (prev_) setenv(name_.c_str(), prev_->c_str(), 1);
    else unsetenv(name_.c_str());
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  std::string name_;
  std::optional<std::string> prev_;
};

static inline uint32_t f32_bits(float f) { return std::bit_cast<uint32_t>(f); }
static inline float bits_f32(uint32_t u) { return std::bit_cast<float>(u); }

// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (matches Metal half() / half4()).
static inline uint16_t f32_to_f16_rne(float f) {
  const uint32_t x = f32_bits(f);
  const uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x7FFFFFu;

  if (exp == 0xFFu) {
    if (mant == 0) return (uint16_t)(sign | 0x7C00u);  // Inf
    uint16_t nan_m = (uint16_t)(mant >> 13);
    if (nan_m == 0) nan_m = 1;
    return (uint16_t)(sign | 0x7E00u | nan_m);         // quiet NaN
  }

  int32_t h_exp = (int32_t)exp - 127 + 15;
  if (h_exp >= 31) return (uint16_t)(sign | 0x7C00u);  // overflow -> Inf

  if (h_exp <= 0) {
    if (h_exp < -10) return sign;                      // underflow -> signed zero
    uint32_t full = mant | 0x800000u;
    uint32_t shift = (uint32_t)(14 - h_exp);           // in [14..24]
    uint32_t half_lsb = 1u << (shift - 1);
    uint32_t rem = full & ((1u << shift) - 1u);
    uint32_t rounded = full >> shift;
    if (rem > half_lsb || (rem == half_lsb && (rounded & 1u))) rounded++;
    return (uint16_t)(sign | rounded);                 // carries cleanly into exp=1 if rounded == 0x400
  }

  uint32_t rem = mant & 0x1FFFu;
  uint32_t h_mant = mant >> 13;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    h_mant++;
    if (h_mant == 0x400u) {
      h_mant = 0;
      h_exp++;
      if (h_exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
  }
  return (uint16_t)(sign | ((uint32_t)h_exp << 10) | h_mant);
}

static inline float f16_to_f32(uint16_t h) { return ref_arch::half_to_float(h); }

// ---- CPU reference kernels mirroring Metal shaders ----

static void ref_f32_to_f16(const float* x, uint16_t* y, size_t count) {
  for (size_t i = 0; i < count; i++) y[i] = f32_to_f16_rne(x[i]);
}

// Mirrors q_mm / q_mm_dense: FP32 accumulation over half inputs/weights, optional y_stride & y_f16.
static void ref_q_mm(const uint16_t* W16, const uint16_t* X16, void* Y, int n, int rows, int cols,
                     int x_stride, int y_stride, bool accumulate, bool y_f16) {
  if (x_stride == 0) x_stride = cols;
  if (y_stride == 0) y_stride = rows;
  for (int t = 0; t < n; t++) {
    const uint16_t* xr = X16 + (size_t)t * x_stride;
    for (int r = 0; r < rows; r++) {
      const uint16_t* wr = W16 + (size_t)r * cols;
      float acc = 0.0f;
      if (accumulate) {
        acc = y_f16 ? f16_to_f32(((const uint16_t*)Y)[(size_t)t * y_stride + r])
                    : ((const float*)Y)[(size_t)t * y_stride + r];
      }
      for (int k = 0; k < cols; k++) acc += f16_to_f32(xr[k]) * f16_to_f32(wr[k]);
      if (y_f16) ((uint16_t*)Y)[(size_t)t * y_stride + r] = f32_to_f16_rne(acc);
      else ((float*)Y)[(size_t)t * y_stride + r] = acc;
    }
  }
}

// Mirrors m_ungroup in src/kernels/model.metal: tmp[g][t][r] -> out[t][g*R + r].
static void ref_m_ungroup(const float* tmp, float* out, int n, int G, int R) {
  for (int g = 0; g < G; g++)
    for (int t = 0; t < n; t++)
      for (int r = 0; r < R; r++)
        out[(size_t)t * G * R + (size_t)g * R + r] = tmp[((size_t)g * n + t) * R + r];
}

// Mirrors arch_rmsnorm / arch_rmsnorm_sg in src/kernels/arch_sample.metal.
static void ref_arch_rmsnorm(const float* x, const float* w, void* y, int rows, int dim, float eps,
                             int in_stride, int out_stride, bool out_f16) {
  if (in_stride == 0) in_stride = dim;
  if (out_stride == 0) out_stride = dim;
  for (int row = 0; row < rows; row++) {
    const float* xr = x + (size_t)row * in_stride;
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += xr[i] * xr[i];
    float r = 1.0f / std::sqrt(ss / (float)dim + eps);
    if (out_f16) {
      uint16_t* yh = (uint16_t*)y + (size_t)row * out_stride;
      for (int i = 0; i < dim; i++) yh[i] = f32_to_f16_rne(xr[i] * r * (w ? w[i] : 1.0f));
    } else {
      float* yr = (float*)y + (size_t)row * out_stride;
      for (int i = 0; i < dim; i++) yr[i] = xr[i] * r * (w ? w[i] : 1.0f);
    }
  }
}

// Mirrors arch_hc_post_pre_n in src/kernels/arch_hc.metal (dim parameterizable for fast CPU test; default 5120).
// Keep one compiled body for all flag combinations: otherwise the compiler may contract/vectorize the inlined copies
// differently and introduce 1-ULP differences between the baseline and fused CPU reference calls.
#if defined(__clang__)
__attribute__((noinline))
#elif defined(__GNUC__)
__attribute__((noinline, noclone))
#endif
static void ref_arch_hc_post_pre_n(const float* h_in, float* h_out, const float* x_sub, const float* mix_prev,
                                   const float* norm_w, float* x_out, uint16_t* x_out16, float* rstd_h,
                                   int n, int dim, float norm_eps, bool has_post, bool has_pre, bool has_pre16) {
  const size_t hcd = (size_t)4 * dim;
  std::vector<float> xp_buf((size_t)dim);
  for (int t = 0; t < n; t++) {
    const float* hi = h_in + (size_t)t * hcd;
    float* ho = h_out + (size_t)t * hcd;
    const float* mp = mix_prev + (size_t)t * 24;
    float pre[4], post[4], comb[16];
    for (int i = 0; i < 4; i++) { pre[i] = mp[i]; post[i] = mp[4 + i]; }
    for (int i = 0; i < 16; i++) comb[i] = mp[8 + i];
    float ssh = 0.0f, ssx = 0.0f;
    for (int d = 0; d < dim; d++) {
      float hn[4];
      for (int j = 0; j < 4; j++) hn[j] = hi[(size_t)j * dim + d];
      if (has_post) {
        float xs = x_sub[(size_t)t * dim + d];
        float r[4];
        for (int i = 0; i < 4; i++) {
          float acc = post[i] * xs;
          for (int j = 0; j < 4; j++) acc += comb[4 * j + i] * hn[j];
          r[i] = acc;
        }
        for (int i = 0; i < 4; i++) { hn[i] = r[i]; ho[(size_t)i * dim + d] = r[i]; }
      }
      float xp = pre[0] * hn[0] + pre[1] * hn[1] + pre[2] * hn[2] + pre[3] * hn[3];
      xp_buf[d] = xp;
      ssh += hn[0] * hn[0] + hn[1] * hn[1] + hn[2] * hn[2] + hn[3] * hn[3];
      ssx += xp * xp;
    }
    float rx = 1.0f / std::sqrt(ssx / (float)dim + norm_eps);
    rstd_h[t] = 1.0f / std::sqrt(ssh / (float)hcd + norm_eps);
    if (has_pre || has_pre16) {
      float* xo = has_pre ? (x_out + (size_t)t * dim) : nullptr;
      uint16_t* xo16 = has_pre16 ? (x_out16 + (size_t)t * dim) : nullptr;
      for (int d = 0; d < dim; d++) {
        float v = xp_buf[d] * rx * norm_w[d];
        if (has_pre) xo[d] = v;
        if (has_pre16) xo16[d] = f32_to_f16_rne(v);
      }
    }
  }
}

// Mirrors q_moe_reduce in src/kernels/quant_moe_prefill.metal.
static void ref_q_moe_reduce(const float* Z, float* Y, const int* slot_of, int n, int total, int dim,
                             int k_per_token, bool has_shared, bool overwrite) {
  for (int t = 0; t < n; t++) {
    for (int c = 0; c < dim; c++) {
      float s = has_shared ? Z[(size_t)(total + t) * dim + c] : 0.0f;
      bool any = has_shared;
      for (int k = 0; k < k_per_token; k++) {
        int i = slot_of[t * k_per_token + k];
        if (i >= 0) { s += Z[(size_t)i * dim + c]; any = true; }
      }
      if (!any && !overwrite) continue;
      float& y = Y[(size_t)t * dim + c];
      if (overwrite) y = s;
      else y += s;
    }
  }
}

// Mirrors q_moe_gather in src/kernels/quant_moe_prefill.metal (F32 X -> F16 Xg).
static void ref_q_moe_gather(const float* X, uint16_t* Xg, const int* tok, int n, int total, int dim,
                             bool has_shared) {
  const int rows = has_shared ? (total + n) : total;
  for (int i = 0; i < rows; i++) {
    const int src = i < total ? tok[i] : (i - total);
    for (int c = 0; c < dim; c++) {
      Xg[(size_t)i * dim + c] = f32_to_f16_rne(X[(size_t)src * dim + c]);
    }
  }
}

// Mirrors q_moe_gather_f16 in src/kernels/quant_moe_prefill.metal (F16 X -> F16 Xg).
static void ref_q_moe_gather_f16(const uint16_t* X16, uint16_t* Xg, const int* tok, int n, int total, int dim,
                                 bool has_shared) {
  const int rows = has_shared ? (total + n) : total;
  for (int i = 0; i < rows; i++) {
    const int src = i < total ? tok[i] : (i - total);
    for (int c = 0; c < dim; c++) {
      Xg[(size_t)i * dim + c] = X16[(size_t)src * dim + c];
    }
  }
}

// ---- Tests ----

void test_f32_to_f16_rne() {
  // Exact edge cases: +/-0, +/-1, tie-to-even (1.0 + 2^-11 -> 1.0; 1.0 + 3*2^-11 -> 1.0 + 2^-10),
  // smallest subnormal, subnormal-to-normal carry, max normal, overflow to Inf, NaN.
  CHECK(f32_to_f16_rne(0.0f) == 0x0000u, "+0.0f");
  CHECK(f32_to_f16_rne(-0.0f) == 0x8000u, "-0.0f");
  CHECK(f32_to_f16_rne(1.0f) == 0x3C00u, "1.0f");
  CHECK(f32_to_f16_rne(-2.0f) == 0xC000u, "-2.0f");
  CHECK(f32_to_f16_rne(1.0f + 0.00048828125f) == 0x3C00u, "tie-to-even down");
  CHECK(f32_to_f16_rne(1.0f + 0.0009765625f + 0.00048828125f) == 0x3C02u, "tie-to-even up");
  CHECK(f32_to_f16_rne(65504.0f) == 0x7BFFu, "max normal half");
  CHECK(f32_to_f16_rne(65520.0f) == 0x7C00u, "overflow -> +Inf");
  CHECK(f32_to_f16_rne(-65520.0f) == 0xFC00u, "overflow -> -Inf");
  CHECK((f32_to_f16_rne(NAN) & 0x7C00u) == 0x7C00u && (f32_to_f16_rne(NAN) & 0x03FFu) != 0, "NaN preserved");
  // Round-trip sanity over all finite half values
  for (uint32_t h = 0; h < 0x10000u; h++) {
    if ((h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0) continue;  // NaN payloads may canonicalize
    uint16_t rt = f32_to_f16_rne(f16_to_f32((uint16_t)h));
    if (rt != (uint16_t)h) {
      CHECK(false, "half round-trip mismatch at 0x%04x -> 0x%04x", h, rt);
      break;
    }
  }
}

void test_stage1_woa_strided_fp16() {
  SplitMix64 rng(0x1111);
  // Mirror 8-group block-diagonal wo_a -> L.o_b (scaled dims preserving 8 groups & strides).
  const int n = 37, G = 8, R = 16, K_g = 32, out_ob = 24;
  const int x_stride = G * K_g;  // 256 (scales 32768)
  const int y_stride = G * R;    // 128 (scales 8192)

  std::vector<float> aout((size_t)n * x_stride);
  for (auto& v : aout) v = rng.f32(-1.5f, 1.5f);
  std::vector<uint16_t> aout16(aout.size());
  ref_f32_to_f16(aout.data(), aout16.data(), aout.size());

  std::vector<uint16_t> w_oa((size_t)G * R * K_g);
  for (auto& v : w_oa) v = f32_to_f16_rne(rng.f32(-0.5f, 0.5f));
  std::vector<uint16_t> w_ob((size_t)out_ob * y_stride);
  for (auto& v : w_ob) v = f32_to_f16_rne(rng.f32(-0.5f, 0.5f));

  // Baseline: grp_c -> FP32 P.otmp -> m_ungroup -> FP32 oa_use -> q_f32_to_f16 -> L.o_b
  std::vector<float> otmp((size_t)G * n * R, 0.0f);
  for (int g = 0; g < G; g++) {
    ref_q_mm(w_oa.data() + (size_t)g * R * K_g,
             aout16.data() + (size_t)g * K_g,
             otmp.data() + (size_t)g * n * R,
             n, R, K_g, x_stride, R, false, false);
  }
  std::vector<float> oa_f32((size_t)n * y_stride, 0.0f);
  ref_m_ungroup(otmp.data(), oa_f32.data(), n, G, R);
  std::vector<uint16_t> oa16_base((size_t)n * y_stride);
  ref_f32_to_f16(oa_f32.data(), oa16_base.data(), oa_f32.size());
  std::vector<float> sub_base((size_t)n * out_ob, 0.0f);
  ref_q_mm(w_ob.data(), oa16_base.data(), sub_base.data(), n, out_ob, y_stride, y_stride, out_ob, false, false);

  // Fused: grp_c writes strided FP16 directly into oa_use -> L.o_b reads oa_use directly
  std::vector<uint16_t> oa16_fused((size_t)n * y_stride, 0xDEADu);
  for (int g = 0; g < G; g++) {
    ref_q_mm(w_oa.data() + (size_t)g * R * K_g,
             aout16.data() + (size_t)g * K_g,
             oa16_fused.data() + (size_t)g * R,
             n, R, K_g, x_stride, y_stride, false, true);
  }
  std::vector<float> sub_fused((size_t)n * out_ob, 0.0f);
  ref_q_mm(w_ob.data(), oa16_fused.data(), sub_fused.data(), n, out_ob, y_stride, y_stride, out_ob, false, false);

  CHECK(oa16_base == oa16_fused, "stage1 wo_a strided FP16 layout 0-ULP mismatch");
  for (size_t i = 0; i < sub_base.size(); i++) {
    if (f32_bits(sub_base[i]) != f32_bits(sub_fused[i])) {
      CHECK(false, "stage1 L.o_b output 0-ULP mismatch at %zu: 0x%08x vs 0x%08x",
            i, f32_bits(sub_base[i]), f32_bits(sub_fused[i]));
      break;
    }
  }

  // Also verify accumulate=true with y_f16=true and y_stride > rows leaves neighboring columns untouched.
  const int acc_stride = R + 12;
  std::vector<uint16_t> y_acc((size_t)n * acc_stride, 0x3C00u);  // 1.0 in half
  std::vector<float> y_acc_base((size_t)n * acc_stride, 1.0f);
  ref_q_mm(w_oa.data(), aout16.data(), y_acc.data() + 4, n, R, K_g, x_stride, acc_stride, true, true);
  ref_q_mm(w_oa.data(), aout16.data(), y_acc_base.data() + 4, n, R, K_g, x_stride, acc_stride, true, false);
  for (int t = 0; t < n; t++) {
    for (int c = 0; c < acc_stride; c++) {
      uint16_t exp = (c >= 4 && c < 4 + R) ? f32_to_f16_rne(y_acc_base[(size_t)t * acc_stride + c]) : 0x3C00u;
      if (y_acc[(size_t)t * acc_stride + c] != exp) {
        CHECK(false, "stage1 accumulate y_f16 mismatch at t=%d c=%d", t, c);
        return;
      }
    }
  }
}

void test_stage2_hc_and_rmsnorm_fp16() {
  SplitMix64 rng(0x2222);

  // 2a: q_a_norm (dim=1280, plus small dim=128 with strides and no weight)
  for (int cfg = 0; cfg < 2; cfg++) {
    const int n = cfg == 0 ? 19 : 23;
    const int dim = cfg == 0 ? 1280 : 128;
    const int in_stride = cfg == 0 ? dim : dim + 16;
    const int out_stride = cfg == 0 ? dim : dim + 8;
    const bool has_w = cfg == 0;
    const float eps = 1e-20f;

    std::vector<float> x((size_t)n * in_stride);
    for (auto& v : x) v = rng.f32(-3.0f, 3.0f);
    std::vector<float> w(dim);
    for (auto& v : w) v = rng.f32(0.5f, 1.5f);

    std::vector<float> y_f32((size_t)n * out_stride, 0.0f);
    ref_arch_rmsnorm(x.data(), has_w ? w.data() : nullptr, y_f32.data(), n, dim, eps, in_stride, out_stride, false);
    std::vector<uint16_t> y16_base((size_t)n * out_stride, 0xBEEFu);
    for (int r = 0; r < n; r++)
      ref_f32_to_f16(y_f32.data() + (size_t)r * out_stride, y16_base.data() + (size_t)r * out_stride, dim);

    std::vector<uint16_t> y16_fused((size_t)n * out_stride, 0xBEEFu);
    ref_arch_rmsnorm(x.data(), has_w ? w.data() : nullptr, y16_fused.data(), n, dim, eps, in_stride, out_stride, true);

    CHECK(y16_base == y16_fused, "stage2a rmsnorm out_f16 cfg=%d 0-ULP mismatch", cfg);
  }

  // 2b: arch_hc_post_pre_n (full dim=5120, has_post=0/1, has_pre=0/1, in-place h_out==h_in)
  const int n = 9, dim = 5120;
  const float norm_eps = 1e-20f;
  for (int has_post = 0; has_post <= 1; has_post++) {
    for (int keep_f32 = 0; keep_f32 <= 1; keep_f32++) {
      std::vector<float> h0((size_t)n * 4 * dim);
      std::vector<float> x_sub((size_t)n * dim);
      std::vector<float> mix_prev((size_t)n * 24);
      std::vector<float> norm_w(dim);
      for (auto& v : h0) v = rng.f32(-1.0f, 1.0f);
      for (auto& v : x_sub) v = rng.f32(-1.0f, 1.0f);
      for (auto& v : mix_prev) v = rng.f32(-0.5f, 0.5f);
      for (auto& v : norm_w) v = rng.f32(0.5f, 1.5f);

      // Baseline: write FP32 x_out -> encode_f32_to_f16
      std::vector<float> h_base = h0;
      std::vector<float> x_base((size_t)n * dim, 0.0f);
      std::vector<float> rstd_base(n, 0.0f);
      ref_arch_hc_post_pre_n(h_base.data(), h_base.data(), has_post ? x_sub.data() : nullptr, mix_prev.data(),
                             norm_w.data(), x_base.data(), nullptr, rstd_base.data(), n, dim, norm_eps,
                             has_post != 0, true, false);
      std::vector<uint16_t> x16_base((size_t)n * dim);
      ref_f32_to_f16(x_base.data(), x16_base.data(), x_base.size());

      // Fused: emit x_out16 directly (with optional FP32 x_out when dbg_pf is active)
      std::vector<float> h_fused = h0;
      std::vector<float> x_fused((size_t)n * dim, 123.456f);
      std::vector<uint16_t> x16_fused((size_t)n * dim, 0xCAFEu);
      std::vector<float> rstd_fused(n, 0.0f);
      ref_arch_hc_post_pre_n(h_fused.data(), h_fused.data(), has_post ? x_sub.data() : nullptr, mix_prev.data(),
                             norm_w.data(), keep_f32 ? x_fused.data() : nullptr, x16_fused.data(), rstd_fused.data(),
                             n, dim, norm_eps, has_post != 0, keep_f32 != 0, true);

      CHECK(memcmp(h_base.data(), h_fused.data(), h_base.size() * 4) == 0,
            "stage2b hc h_out mismatch (has_post=%d keep_f32=%d)", has_post, keep_f32);
      CHECK(memcmp(rstd_base.data(), rstd_fused.data(), rstd_base.size() * 4) == 0,
            "stage2b hc rstd_h mismatch (has_post=%d keep_f32=%d)", has_post, keep_f32);
      CHECK(x16_base == x16_fused, "stage2b hc x_out16 0-ULP mismatch (has_post=%d keep_f32=%d)", has_post, keep_f32);
      if (keep_f32) {
        CHECK(memcmp(x_base.data(), x_fused.data(), x_base.size() * 4) == 0,
              "stage2b hc FP32 x_out mismatch when dbg_pf active");
      } else {
        // Verify FP32 buffer was untouched when has_pre == 0
        CHECK(f32_bits(x_fused[0]) == f32_bits(123.456f), "stage2b hc x_out unexpectedly modified");
      }
    }
  }
}

void test_stage3_shared_router_fp16() {
  SplitMix64 rng(0x3333);
  const int n = 41, cols = 256, n_exp = 384;

  std::vector<float> px((size_t)n * cols);
  for (auto& v : px) v = rng.f32(-2.0f, 2.0f);
  const std::vector<float> px_orig = px;

  std::vector<uint16_t> w_gate0((size_t)n_exp * cols);
  std::vector<uint16_t> w_gate1((size_t)n_exp * cols);
  for (auto& v : w_gate0) v = f32_to_f16_rne(rng.f32(-0.5f, 0.5f));
  for (auto& v : w_gate1) v = f32_to_f16_rne(rng.f32(-0.5f, 0.5f));

  // Baseline: two separate encode_matmul calls (each converts P.x -> mm_scratch)
  std::vector<uint16_t> x16_a((size_t)n * cols), x16_b((size_t)n * cols);
  ref_f32_to_f16(px.data(), x16_a.data(), px.size());
  std::vector<float> rlog_base((size_t)n * n_exp, 0.0f);
  ref_q_mm(w_gate0.data(), x16_a.data(), rlog_base.data(), n, n_exp, cols, cols, n_exp, false, false);
  ref_f32_to_f16(px.data(), x16_b.data(), px.size());
  std::vector<float> plog_base((size_t)n * n_exp, 0.0f);
  ref_q_mm(w_gate1.data(), x16_b.data(), plog_base.data(), n, n_exp, cols, cols, n_exp, false, false);

  // Fused: single conversion of P.x -> x16 shared by both gate_inp matmuls
  std::vector<uint16_t> x16_shared((size_t)n * cols);
  ref_f32_to_f16(px.data(), x16_shared.data(), px.size());
  std::vector<float> rlog_fused((size_t)n * n_exp, 0.0f);
  std::vector<float> plog_fused((size_t)n * n_exp, 0.0f);
  ref_q_mm(w_gate0.data(), x16_shared.data(), rlog_fused.data(), n, n_exp, cols, cols, n_exp, false, false);
  ref_q_mm(w_gate1.data(), x16_shared.data(), plog_fused.data(), n, n_exp, cols, cols, n_exp, false, false);

  CHECK(memcmp(rlog_base.data(), rlog_fused.data(), rlog_base.size() * 4) == 0, "stage3 rlog 0-ULP mismatch");
  CHECK(memcmp(plog_base.data(), plog_fused.data(), plog_base.size() * 4) == 0, "stage3 plog_n 0-ULP mismatch");
  CHECK(memcmp(px.data(), px_orig.data(), px.size() * 4) == 0, "stage3 P.x FP32 mutated");
}

void test_stage4_moe_overwrite() {
  SplitMix64 rng(0x4444);
  const int n = 32, dim = 64, K = 6, ngroups = 3;

  // Test both has_shared_g0=true (normal DS4.1 layer) and has_shared_g0=false (sparse empty tokens).
  for (int shared_g0 = 0; shared_g0 <= 1; shared_g0++) {
    // Build per-group routing slots:
    // - tokens 0..3: EMPTY in group 0, active in groups 1..2
    // - tokens 4..7: EMPTY in ALL groups (verifies overwrite=1 zeroes stale P.sub even with no experts anywhere!)
    // - tokens 8..31: mixed experts across groups 0..2
    std::vector<std::vector<int>> slot_of(ngroups, std::vector<int>(n * K, -1));
    std::vector<int> totals(ngroups, 0);
    for (int t = 0; t < n; t++) {
      if (t >= 4 && t < 8) continue;  // completely empty across all groups
      for (int k = 0; k < K; k++) {
        int g = (int)(rng.next() % ngroups);
        if (t < 4 && g == 0) g = 1;   // force empty in group 0
        slot_of[g][t * K + k] = totals[g]++;
      }
    }

    // Generate deterministic Z buffers (avoiding -0.0f so 0.0f + s == s bit-exact in all cases)
    std::vector<std::vector<float>> Z(ngroups);
    for (int g = 0; g < ngroups; g++) {
      int rows = totals[g] + ((g == 0 && shared_g0) ? n : 0);
      Z[g].resize((size_t)rows * dim);
      for (auto& v : Z[g]) {
        float val = rng.f32(-2.0f, 2.0f);
        if (val == 0.0f) val = 0.0f;  // canonical +0.0f
        v = val;
      }
    }

    // Stale sentinel data in P.sub (from previous L.o_b output)
    std::vector<float> stale((size_t)n * dim);
    for (auto& v : stale) v = rng.f32(10.0f, 50.0f);

    // Baseline: fill(P.sub, 0) + all groups with overwrite=false
    std::vector<float> y_base((size_t)n * dim, 0.0f);
    for (int g = 0; g < ngroups; g++) {
      ref_q_moe_reduce(Z[g].data(), y_base.data(), slot_of[g].data(), n, totals[g], dim, K,
                       (g == 0 && shared_g0 != 0), false);
    }

    // Fused: NO fill(P.sub, 0) (starts from stale!), group 0 uses overwrite=true, groups 1..2 use overwrite=false
    std::vector<float> y_fused = stale;
    for (int g = 0; g < ngroups; g++) {
      ref_q_moe_reduce(Z[g].data(), y_fused.data(), slot_of[g].data(), n, totals[g], dim, K,
                       (g == 0 && shared_g0 != 0), g == 0);
    }

    for (size_t i = 0; i < y_base.size(); i++) {
      if (f32_bits(y_base[i]) != f32_bits(y_fused[i])) {
        CHECK(false, "stage4 moe overwrite mismatch (shared_g0=%d) at %zu: base=0x%08x fused=0x%08x",
              shared_g0, i, f32_bits(y_base[i]), f32_bits(y_fused[i]));
        break;
      }
    }
    // Explicitly verify sparse empty tokens (4..7) when !shared_g0 were zeroed (not stale)
    if (!shared_g0) {
      for (int t = 4; t < 8; t++) {
        for (int c = 0; c < dim; c++) {
          if (f32_bits(y_fused[(size_t)t * dim + c]) != 0u) {
            CHECK(false, "stage4 sparse empty token t=%d c=%d not zeroed: 0x%08x",
                  t, c, f32_bits(y_fused[(size_t)t * dim + c]));
            return;
          }
        }
      }
    }
  }
}

void test_stage5_direct_ffn_f16_and_moe_gather() {
  SplitMix64 rng(0x5555);

  // 5a: Full dim=5120 hc_ffn direct F16 into first half of P.x -> router + q_moe_gather_f16
  {
    const int n = 11, dim = 5120, n_exp_router = 16;
    const float norm_eps = 1e-20f;
    std::vector<float> h0((size_t)n * 4 * dim);
    std::vector<float> x_sub((size_t)n * dim);
    std::vector<float> mix_prev((size_t)n * 24);
    std::vector<float> norm_w(dim);
    for (auto& v : h0) v = rng.f32(-1.5f, 1.5f);
    for (auto& v : x_sub) v = rng.f32(-1.5f, 1.5f);
    for (auto& v : mix_prev) v = rng.f32(-0.5f, 0.5f);
    for (auto& v : norm_w) v = rng.f32(0.5f, 1.5f);

    // Baseline: hc_ffn writes F32 P.x -> router converts F32->F16 -> q_moe_gather converts F32->F16
    std::vector<float> h_base = h0;
    std::vector<float> px_f32((size_t)n * dim, 0.0f);
    std::vector<float> rstd_base(n, 0.0f);
    ref_arch_hc_post_pre_n(h_base.data(), h_base.data(), x_sub.data(), mix_prev.data(), norm_w.data(),
                           px_f32.data(), nullptr, rstd_base.data(), n, dim, norm_eps, true, true, false);
    std::vector<uint16_t> router_x16_base((size_t)n * dim);
    ref_f32_to_f16(px_f32.data(), router_x16_base.data(), px_f32.size());

    // Direct F16: hc_ffn writes F16 into first half of P.x (uint16_t[n*dim]), leaving second half untouched
    std::vector<float> h_fused = h0;
    std::vector<uint16_t> px_buf((size_t)n * dim * 2, 0xA55Au);  // models F32-sized P.x buffer in 16-bit units
    std::vector<float> rstd_fused(n, 0.0f);
    ref_arch_hc_post_pre_n(h_fused.data(), h_fused.data(), x_sub.data(), mix_prev.data(), norm_w.data(),
                           nullptr, px_buf.data(), rstd_fused.data(), n, dim, norm_eps, true, false, true);

    CHECK(memcmp(h_base.data(), h_fused.data(), h_base.size() * 4) == 0, "stage5a hc_ffn h_out mismatch");
    CHECK(memcmp(rstd_base.data(), rstd_fused.data(), rstd_base.size() * 4) == 0, "stage5a hc_ffn rstd mismatch");
    CHECK(memcmp(router_x16_base.data(), px_buf.data(), router_x16_base.size() * 2) == 0,
          "stage5a hc_ffn direct F16 into P.x 0-ULP mismatch");
    // Verify upper half of P.x was untouched
    for (size_t i = (size_t)n * dim; i < px_buf.size(); i++) {
      if (px_buf[i] != 0xA55Au) {
        CHECK(false, "stage5a upper half of P.x modified at half-index %zu", i);
        break;
      }
    }

    // Router matmul parity (L.gate_inp and L[l+1].gate_inp)
    std::vector<uint16_t> w_gate0((size_t)n_exp_router * dim);
    std::vector<uint16_t> w_gate1((size_t)n_exp_router * dim);
    for (auto& v : w_gate0) v = f32_to_f16_rne(rng.f32(-0.25f, 0.25f));
    for (auto& v : w_gate1) v = f32_to_f16_rne(rng.f32(-0.25f, 0.25f));
    std::vector<float> rlog_base((size_t)n * n_exp_router), plog_base((size_t)n * n_exp_router);
    std::vector<float> rlog_f16((size_t)n * n_exp_router), plog_f16((size_t)n * n_exp_router);
    ref_q_mm(w_gate0.data(), router_x16_base.data(), rlog_base.data(), n, n_exp_router, dim, dim, n_exp_router, false, false);
    ref_q_mm(w_gate1.data(), router_x16_base.data(), plog_base.data(), n, n_exp_router, dim, dim, n_exp_router, false, false);
    ref_q_mm(w_gate0.data(), px_buf.data(), rlog_f16.data(), n, n_exp_router, dim, dim, n_exp_router, false, false);
    ref_q_mm(w_gate1.data(), px_buf.data(), plog_f16.data(), n, n_exp_router, dim, dim, n_exp_router, false, false);
    CHECK(memcmp(rlog_base.data(), rlog_f16.data(), rlog_base.size() * 4) == 0, "stage5a router rlog 0-ULP mismatch");
    CHECK(memcmp(plog_base.data(), plog_f16.data(), plog_base.size() * 4) == 0, "stage5a router plog_n 0-ULP mismatch");

    // q_moe_gather_f16 parity across has_shared=true/false and sparse/empty/duplicate routed token lists
    const std::vector<std::vector<int>> tok_cases = {
        {},                                      // sparse empty group (total == 0)
        {0, 0, 3, 7, 10, 3},                     // sparse subset with duplicates
        {10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 5},   // reversed + duplicate
    };
    for (size_t ci = 0; ci < tok_cases.size(); ci++) {
      const auto& tok = tok_cases[ci];
      const int total = (int)tok.size();
      for (int has_shared = 0; has_shared <= 1; has_shared++) {
        const size_t rows = (size_t)(has_shared ? (total + n) : total);
        std::vector<uint16_t> xg_base(rows * dim, 0xBEEFu);
        std::vector<uint16_t> xg_f16(rows * dim, 0xCAFEu);
        ref_q_moe_gather(px_f32.data(), xg_base.data(), tok.data(), n, total, dim, has_shared != 0);
        ref_q_moe_gather_f16(px_buf.data(), xg_f16.data(), tok.data(), n, total, dim, has_shared != 0);
        CHECK(xg_base == xg_f16, "stage5a q_moe_gather_f16 0-ULP mismatch (case=%zu has_shared=%d)", ci, has_shared);
      }
    }
  }

  // 5b: Boundary & subnormal values (signed zero, subnormal, tie-to-even, max normal, overflow to Inf)
  {
    const int n = 4, dim = 16;
    const float specials[16] = {
        0.0f, -0.0f, 1e-7f, -5.9604645e-8f, 6.0975552e-5f, 6.1035156e-5f,
        1.0f + 0.00048828125f, 1.0f + 0.0009765625f + 0.00048828125f,
        -1.0f - 0.00048828125f, 65504.0f, -65504.0f, 65520.0f, -65520.0f,
        0.33333334f, -123.456789f, 3.1415927f,
    };
    std::vector<float> px_f32((size_t)n * dim);
    for (int t = 0; t < n; t++)
      for (int c = 0; c < dim; c++)
        px_f32[(size_t)t * dim + c] = specials[(c + t * 3) % 16];
    std::vector<uint16_t> px_f16(px_f32.size());
    ref_f32_to_f16(px_f32.data(), px_f16.data(), px_f32.size());

    const std::vector<int> tok = {3, 0, 2, 2, 1};
    const int total = (int)tok.size();
    std::vector<uint16_t> xg_base((size_t)(total + n) * dim);
    std::vector<uint16_t> xg_f16((size_t)(total + n) * dim);
    ref_q_moe_gather(px_f32.data(), xg_base.data(), tok.data(), n, total, dim, true);
    ref_q_moe_gather_f16(px_f16.data(), xg_f16.data(), tok.data(), n, total, dim, true);
    CHECK(xg_base == xg_f16, "stage5b q_moe_gather_f16 boundary/subnormal 0-ULP mismatch");
  }
}

void test_flag_gating() {
  // Unset: default 1 for stages 1..4, default 0 for ATTN_F16 and FFN_F16
  {
    ScopedEnv m("MACSEEK_PF_FUSE", nullptr);
    ScopedEnv s1("MACSEEK_PF_FUSE_WOA", nullptr);
    ScopedEnv s2("MACSEEK_PF_FUSE_HC_NORM", nullptr);
    ScopedEnv s3("MACSEEK_PF_FUSE_ROUTER", nullptr);
    ScopedEnv s4("MACSEEK_PF_FUSE_MOE_OVERWRITE", nullptr);
    ScopedEnv s5("MACSEEK_PF_FUSE_ATTN_F16", nullptr);
    ScopedEnv s6("MACSEEK_PF_FUSE_FFN_F16", nullptr);
    auto o = ms::PrefillFuseOpts::from_env();
    CHECK(o.woa && o.hc_norm && o.router && o.moe_overwrite, "default MACSEEK_PF_FUSE must be all on for stages 1..4");
    CHECK(!o.attn_f16 && !o.ffn_f16, "default ATTN_F16 and FFN_F16 must be off");
  }
  // Master=0: all off
  {
    ScopedEnv m("MACSEEK_PF_FUSE", "0");
    ScopedEnv s1("MACSEEK_PF_FUSE_WOA", nullptr);
    ScopedEnv s2("MACSEEK_PF_FUSE_HC_NORM", nullptr);
    ScopedEnv s3("MACSEEK_PF_FUSE_ROUTER", nullptr);
    ScopedEnv s4("MACSEEK_PF_FUSE_MOE_OVERWRITE", nullptr);
    ScopedEnv s5("MACSEEK_PF_FUSE_ATTN_F16", nullptr);
    ScopedEnv s6("MACSEEK_PF_FUSE_FFN_F16", nullptr);
    auto o = ms::PrefillFuseOpts::from_env();
    CHECK(!o.woa && !o.hc_norm && !o.router && !o.moe_overwrite && !o.attn_f16 && !o.ffn_f16,
          "MACSEEK_PF_FUSE=0 must disable all");
  }
  // Master=1: stages 1..4 on, ATTN_F16 and FFN_F16 remain default off until explicitly enabled
  {
    ScopedEnv m("MACSEEK_PF_FUSE", "1");
    ScopedEnv s1("MACSEEK_PF_FUSE_WOA", nullptr);
    ScopedEnv s2("MACSEEK_PF_FUSE_HC_NORM", nullptr);
    ScopedEnv s3("MACSEEK_PF_FUSE_ROUTER", nullptr);
    ScopedEnv s4("MACSEEK_PF_FUSE_MOE_OVERWRITE", nullptr);
    ScopedEnv s5("MACSEEK_PF_FUSE_ATTN_F16", nullptr);
    ScopedEnv s6("MACSEEK_PF_FUSE_FFN_F16", nullptr);
    auto o = ms::PrefillFuseOpts::from_env();
    CHECK(o.woa && o.hc_norm && o.router && o.moe_overwrite, "MACSEEK_PF_FUSE=1 must enable stages 1..4");
    CHECK(!o.attn_f16 && !o.ffn_f16, "MACSEEK_PF_FUSE=1 must keep ATTN_F16/FFN_F16 default off");
  }
  // Master=1 with per-stage disable overrides + independent ATTN_F16 enable
  {
    ScopedEnv m("MACSEEK_PF_FUSE", "1");
    ScopedEnv s1("MACSEEK_PF_FUSE_WOA", "0");
    ScopedEnv s2("MACSEEK_PF_FUSE_HC_NORM", nullptr);
    ScopedEnv s3("MACSEEK_PF_FUSE_ROUTER", "0");
    ScopedEnv s4("MACSEEK_PF_FUSE_MOE_OVERWRITE", nullptr);
    ScopedEnv s5("MACSEEK_PF_FUSE_ATTN_F16", "1");
    ScopedEnv s6("MACSEEK_PF_FUSE_FFN_F16", nullptr);
    auto o = ms::PrefillFuseOpts::from_env();
    CHECK(!o.woa && o.hc_norm && !o.router && o.moe_overwrite && o.attn_f16 && !o.ffn_f16,
          "per-stage 0 overrides master=1 and ATTN_F16 enables independently");
  }
  // Master=0 with per-stage enable overrides + independent FFN_F16 enable
  {
    ScopedEnv m("MACSEEK_PF_FUSE", "0");
    ScopedEnv s1("MACSEEK_PF_FUSE_WOA", nullptr);
    ScopedEnv s2("MACSEEK_PF_FUSE_HC_NORM", "1");
    ScopedEnv s3("MACSEEK_PF_FUSE_ROUTER", nullptr);
    ScopedEnv s4("MACSEEK_PF_FUSE_MOE_OVERWRITE", "1");
    ScopedEnv s5("MACSEEK_PF_FUSE_ATTN_F16", "0");
    ScopedEnv s6("MACSEEK_PF_FUSE_FFN_F16", "1");
    auto o = ms::PrefillFuseOpts::from_env();
    CHECK(!o.woa && o.hc_norm && !o.router && o.moe_overwrite && !o.attn_f16 && o.ffn_f16,
          "per-stage 1 overrides master=0 and FFN_F16 enables independently");
  }
  // Both ATTN_F16 and FFN_F16 enabled explicitly
  {
    ScopedEnv m("MACSEEK_PF_FUSE", nullptr);
    ScopedEnv s5("MACSEEK_PF_FUSE_ATTN_F16", "1");
    ScopedEnv s6("MACSEEK_PF_FUSE_FFN_F16", "1");
    auto o = ms::PrefillFuseOpts::from_env();
    CHECK(o.attn_f16 && o.ffn_f16, "both ATTN_F16 and FFN_F16 enabled explicitly");
  }

  // Fallback guard predicates for direct F16 attention and FFN boundaries
  {
    ms::PrefillFuseOpts on;
    on.woa = true; on.router = true; on.attn_f16 = true; on.ffn_f16 = true;

    CHECK(ms::use_direct_attn_f16(on, 64, 16, true, false, false), "direct attn_f16 active on standard chunked prefill");
    CHECK(!ms::use_direct_attn_f16(on, 16, 16, true, false, false), "attn_f16 disabled when n <= mvn_max");
    CHECK(!ms::use_direct_attn_f16(on, 1, 16, true, false, false), "attn_f16 disabled on decode n == 1");
    CHECK(!ms::use_direct_attn_f16(on, 64, 16, false, false, false), "attn_f16 disabled when folded attention inactive");
    CHECK(!ms::use_direct_attn_f16(on, 64, 16, true, true, false), "attn_f16 disabled when o_.actq_out is set");
    CHECK(!ms::use_direct_attn_f16(on, 64, 16, true, false, true), "attn_f16 disabled when dbg_pf_on is set");
    {
      auto no_woa = on; no_woa.woa = false;
      CHECK(!ms::use_direct_attn_f16(no_woa, 64, 16, true, false, false), "attn_f16 disabled when woa is off");
    }
    {
      auto no_flag = on; no_flag.attn_f16 = false;
      CHECK(!ms::use_direct_attn_f16(no_flag, 64, 16, true, false, false), "attn_f16 disabled when flag is off");
    }

    CHECK(ms::use_direct_ffn_f16(on, false, 64, 16, false, false), "direct ffn_f16 active on standard chunked prefill");
    CHECK(!ms::use_direct_ffn_f16(on, true, 64, 16, false, false), "ffn_f16 disabled on decode");
    CHECK(!ms::use_direct_ffn_f16(on, false, 16, 16, false, false), "ffn_f16 disabled when n <= mvn_max");
    CHECK(!ms::use_direct_ffn_f16(on, false, 64, 16, true, false), "ffn_f16 disabled when dbg_pf is set");
    CHECK(!ms::use_direct_ffn_f16(on, false, 64, 16, false, true), "ffn_f16 disabled when dbg_pf_on is set");
    {
      auto no_router = on; no_router.router = false;
      CHECK(!ms::use_direct_ffn_f16(no_router, false, 64, 16, false, false), "ffn_f16 disabled when router is off");
    }
    {
      auto no_flag = on; no_flag.ffn_f16 = false;
      CHECK(!ms::use_direct_ffn_f16(no_flag, false, 64, 16, false, false), "ffn_f16 disabled when flag is off");
    }
  }
}

}  // namespace

int main() {
  test_f32_to_f16_rne();
  test_stage1_woa_strided_fp16();
  test_stage2_hc_and_rmsnorm_fp16();
  test_stage3_shared_router_fp16();
  test_stage4_moe_overwrite();
  test_stage5_direct_ffn_f16_and_moe_gather();
  test_flag_gating();
  printf("test_prefill_fuse: %s\n", g_fails ? "FAILED" : "all 0-ULP checks OK");
  return g_fails ? 1 : 0;
}
