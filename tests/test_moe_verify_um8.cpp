// Portable CPU tests for MACSEEK_MOE_GU_UM8 opt-in flag parsing, uM/uM8 kernel-name and nu>=5 tile selection
// across n=1..8, single-pass weight unpack counts for nu=5..8, and 0-ULP bit-exact equivalence between MT=8,
// MT=4, and sequential single-token reference evaluation (including ksplit > 1 and SwiGLU clamp paths).
#include "kernels/quant.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

static int g_fails = 0;
#define CHECK(cond, ...)                                                                        \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      g_fails++;                                                                                \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                      \
      fprintf(stderr, __VA_ARGS__);                                                             \
      fprintf(stderr, "\n");                                                                    \
    }                                                                                           \
  } while (0)

namespace {

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* val) : name_(name) {
    if (const char* cur = std::getenv(name)) prev_ = std::string(cur);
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

inline uint32_t fbits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

inline float q_swiglu_ref(float g, float u, float w) {
  g = std::min(g, 10.f);
  u = std::max(-10.f, std::min(10.f, u));
  return g / (1.f + std::exp(-g)) * u * w;
}

struct SplitMix64 {
  uint64_t s;
  explicit SplitMix64(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  float next_f(float scale) {
    return ((float)(int32_t)(next() >> 33) / 1073741824.f) * scale;
  }
};

// Mirrors q_moe_gu_t_r_uM<QR, NR=1, MT> loop and reduction structure for a single output row
// and tracks total weight-block unpack calls across all simdgroups/lanes.
struct SimResult {
  std::vector<float> h_row;  // [n_tokens * n_routed] for this row
  uint64_t unpack_passes = 0;
  uint64_t unpack_calls = 0;
};

template <int MT>
SimResult sim_uM_row(const ms::q::UniqueGuDesc& desc, int n_tokens, int n_routed, int nb, int lpb, int ks,
                     const std::vector<float>& g_blk, const std::vector<float>& u_blk,
                     const std::vector<float>& x_blk, const std::vector<float>& wts) {
  // g_blk / u_blk: [nb * lpb] unpacked per-(block, sublane) weights
  // x_blk: [n_tokens * nb * lpb] per-token activations aligned with (ib, sub)
  SimResult res;
  res.h_row.assign((size_t)n_tokens * (size_t)n_routed, 0.f);
  const uint32_t nu = desc.n_uses;
  if (nu < 2u) return res;

  const int bpi = 32 / lpb;
  std::vector<float> red_g((size_t)ks, 0.f);
  std::vector<float> red_u((size_t)ks, 0.f);

  for (uint32_t m0 = 0; m0 < nu; m0 += MT) {
    res.unpack_passes++;
    const uint32_t rem = std::min<uint32_t>(MT, nu - m0);
    std::array<uint32_t, MT> toks{};
    std::array<uint32_t, MT> tks{};
    for (uint32_t j = 0; j < MT; j++) {
      uint32_t pk = j < rem ? desc.tk[m0 + j] : 0u;
      toks[j] = pk >> 4;
      tks[j] = (pk >> 4) * (uint32_t)n_routed + (pk & 15u);
    }

    // Per-ks simdgroup accumulators: [ks][32][MT]
    std::vector<std::array<std::array<float, MT>, 32>> ag((size_t)ks);
    std::vector<std::array<std::array<float, MT>, 32>> au((size_t)ks);
    for (int kk = 0; kk < ks; kk++) {
      for (int lane = 0; lane < 32; lane++) {
        ag[kk][lane].fill(0.f);
        au[kk][lane].fill(0.f);
      }
    }

    for (int kk = 0; kk < ks; kk++) {
      for (int lane = 0; lane < 32; lane++) {
        const int sub = lane % lpb;
        const int slot = lane / lpb;
        for (int ib = kk * bpi + slot; ib < nb; ib += ks * bpi) {
          // One gate + one up QR::unpack() per (ib, lane) shared across all j < rem
          const float ug = g_blk[(size_t)ib * lpb + sub];
          const float uu = u_blk[(size_t)ib * lpb + sub];
          res.unpack_calls += 2;
          for (uint32_t j = 0; j < MT; j++) {
            if (j < rem) {
              const float xr = x_blk[((size_t)toks[j] * nb + ib) * lpb + sub];
              ag[kk][lane][j] = std::fma(ug, xr, ag[kk][lane][j]);
              au[kk][lane][j] = std::fma(uu, xr, au[kk][lane][j]);
            }
          }
        }
      }
    }

    // Sequential per-j simd_sum + q_gu_epilogue (reusing red_g/red_u with barrier when ks > 1)
    for (uint32_t j = 0; j < MT; j++) {
      if (j < rem) {
        for (int kk = 0; kk < ks; kk++) {
          float sg = 0.f, su = 0.f;
          for (int lane = 0; lane < 32; lane++) {
            sg += ag[kk][lane][j];
            su += au[kk][lane][j];
          }
          red_g[kk] = sg;
          red_u[kk] = su;
        }
        float tot_g = 0.f, tot_u = 0.f;
        if (ks > 1) {
          for (int kk = 0; kk < ks; kk++) {
            tot_g += red_g[kk];
            tot_u += red_u[kk];
          }
        } else {
          tot_g = red_g[0];
          tot_u = red_u[0];
        }
        res.h_row[tks[j]] = q_swiglu_ref(tot_g, tot_u, wts[tks[j]]);
      }
    }
  }
  return res;
}

// Sequential single-token reference (matches q_gu_rows + q_gu_epilogue for n=1 decode).
std::vector<float> sim_seq_row(const ms::q::UniqueGuDesc& desc, int n_tokens, int n_routed, int nb, int lpb, int ks,
                               const std::vector<float>& g_blk, const std::vector<float>& u_blk,
                               const std::vector<float>& x_blk, const std::vector<float>& wts) {
  std::vector<float> out((size_t)n_tokens * (size_t)n_routed, 0.f);
  const int bpi = 32 / lpb;
  for (uint32_t idx = 0; idx < desc.n_uses; idx++) {
    const uint32_t pk = desc.tk[idx];
    const uint32_t tok = pk >> 4;
    const uint32_t tk = tok * (uint32_t)n_routed + (pk & 15u);
    std::vector<float> red_g((size_t)ks, 0.f), red_u((size_t)ks, 0.f);
    for (int kk = 0; kk < ks; kk++) {
      float sg = 0.f, su = 0.f;
      for (int lane = 0; lane < 32; lane++) {
        const int sub = lane % lpb;
        const int slot = lane / lpb;
        float lg = 0.f, lu = 0.f;
        for (int ib = kk * bpi + slot; ib < nb; ib += ks * bpi) {
          const float ug = g_blk[(size_t)ib * lpb + sub];
          const float uu = u_blk[(size_t)ib * lpb + sub];
          const float xr = x_blk[((size_t)tok * nb + ib) * lpb + sub];
          lg = std::fma(ug, xr, lg);
          lu = std::fma(uu, xr, lu);
        }
        sg += lg;
        su += lu;
      }
      red_g[kk] = sg;
      red_u[kk] = su;
    }
    float tot_g = 0.f, tot_u = 0.f;
    if (ks > 1) {
      for (int kk = 0; kk < ks; kk++) {
        tot_g += red_g[kk];
        tot_u += red_u[kk];
      }
    } else {
      tot_g = red_g[0];
      tot_u = red_u[0];
    }
    out[tk] = q_swiglu_ref(tot_g, tot_u, wts[tk]);
  }
  return out;
}

void test_layout_invariants() {
  static_assert(sizeof(ms::q::UniqueGuDesc) == 56, "UniqueGuDesc must remain 56 bytes (0.00 MB growth)");
  static_assert(sizeof(ms::q::UniqueGuDesc::tk) / sizeof(ms::q::UniqueGuDesc::tk[0]) == 8,
                "UniqueGuDesc::tk must hold 8 tokens");
  CHECK(sizeof(ms::q::UniqueGuDesc) == 56, "UniqueGuDesc size is 56 bytes");
}

void test_env_parsing() {
  // Unset defaults to false (0, opt-in)
  {
    ScopedEnv g("MACSEEK_MOE_GU_UM8", nullptr);
    CHECK(ms::q::moe_gu_um8_from_env() == false, "unset MACSEEK_MOE_GU_UM8 defaults to false (opt-in)");
    CHECK(ms::q::moe_gu_um8_from_env(true) == true, "unset MACSEEK_MOE_GU_UM8 respects dflt=true");
  }

  // Empty string falls back to default
  {
    ScopedEnv g("MACSEEK_MOE_GU_UM8", "");
    CHECK(ms::q::moe_gu_um8_from_env() == false, "empty MACSEEK_MOE_GU_UM8 -> dflt false");
    CHECK(ms::q::moe_gu_um8_from_env(true) == true, "empty MACSEEK_MOE_GU_UM8 -> dflt true");
  }

  // Explicit numeric values: 0 disables, non-zero explicitly enables the opt-in path
  {
    ScopedEnv g0("MACSEEK_MOE_GU_UM8", "0");
    CHECK(ms::q::moe_gu_um8_from_env() == false, "MACSEEK_MOE_GU_UM8=0 -> false");
    CHECK(ms::q::moe_gu_um8_from_env(true) == false, "MACSEEK_MOE_GU_UM8=0 overrides dflt=true");
  }
  for (const char* truthy : {"1", "2", "-1", "42"}) {
    ScopedEnv g("MACSEEK_MOE_GU_UM8", truthy);
    CHECK(ms::q::moe_gu_um8_from_env() == true, "MACSEEK_MOE_GU_UM8=%s explicitly enables um8", truthy);
  }

  // Malformed values fall back safely to default
  for (const char* bad : {"abc", "1abc", "true", "false", "   ", "999999999999999999999999"}) {
    ScopedEnv g("MACSEEK_MOE_GU_UM8", bad);
    CHECK(ms::q::moe_gu_um8_from_env() == false, "malformed MACSEEK_MOE_GU_UM8='%s' -> dflt false", bad);
    CHECK(ms::q::moe_gu_um8_from_env(true) == true, "malformed MACSEEK_MOE_GU_UM8='%s' -> dflt true", bad);
  }
}

void test_kernel_selection() {
  struct RoutedCase {
    ms::q::QType t;
    const char* name;
  };
  const RoutedCase routed[] = {
      {ms::q::QType::IQ1_S, "iq1_s"},
      {ms::q::QType::IQ1_M, "iq1_m"},
      {ms::q::QType::IQ2_XXS, "iq2_xxs"},
      {ms::q::QType::IQ2_XS, "iq2_xs"},
      {ms::q::QType::IQ2_S, "iq2_s"},
      {ms::q::QType::IQ3_XXS, "iq3_xxs"},
      {ms::q::QType::IQ3_S, "iq3_s"},
      {ms::q::QType::Q2_K, "q2_k"},
      {ms::q::QType::Q3_K, "q3_k"},
      {ms::q::QType::Q4_K, "q4_k"},
      {ms::q::QType::MXFP4, "mxfp4"},
      {ms::q::QType::Q1_0, "q1_0"},
  };

  for (int n = 1; n <= 8; n++) {
    const bool expect_um8 = (n >= 5);
    CHECK(ms::q::moe_verify_use_um8(n, true) == expect_um8, "use_um8(n=%d, enabled=true) == %d", n, (int)expect_um8);
    CHECK(ms::q::moe_verify_use_um8(n, false) == false, "use_um8(n=%d, enabled=false) == false", n);
    for (uint32_t nu = 2; nu <= 8; nu++) {
      const bool expect_tile8 = expect_um8 && nu >= 5;
      CHECK(ms::q::moe_verify_use_um8_tile(n, nu, true) == expect_tile8, "use_um8_tile(n=%d, nu=%u, enabled=true)",
            n, nu);
      CHECK(ms::q::moe_verify_use_um8_tile(n, nu, false) == false, "use_um8_tile(n=%d, nu=%u, enabled=false)", n,
            nu);
    }

    for (const auto& rc : routed) {
      const std::string expect_m4 = std::string("q_moe_gu_t_r_uM_") + rc.name + "_r1";
      const std::string expect_m8 = std::string("q_moe_gu_t_r_uM8_") + rc.name + "_r1";
      const std::string got_m4 = ms::q::moe_verify_um_kernel_name(rc.t, false);
      const std::string got_m8 = ms::q::moe_verify_um_kernel_name(rc.t, true);
      CHECK(got_m4 == expect_m4, "n=%d %s MT=4: got '%s', expected '%s'", n, rc.name, got_m4.c_str(),
            expect_m4.c_str());
      CHECK(got_m8 == expect_m8, "n=%d %s MT=8: got '%s', expected '%s'", n, rc.name, got_m8.c_str(),
            expect_m8.c_str());
    }
  }

  // Unsupported types return empty kernel name
  for (ms::q::QType unsupported :
       {ms::q::QType::F32, ms::q::QType::F16, ms::q::QType::BF16, ms::q::QType::Q5_K, ms::q::QType::Q6_K,
        ms::q::QType::Q8_0}) {
    CHECK(ms::q::moe_verify_um_kernel_name(unsupported, false).empty(),
          "unsupported type %s returns empty MT=4 kernel name", ms::q::type_name(unsupported));
    CHECK(ms::q::moe_verify_um_kernel_name(unsupported, true).empty(),
          "unsupported type %s returns empty MT=8 kernel name", ms::q::type_name(unsupported));
  }
}

void test_single_pass_and_bit_exactness() {
  const int n_tokens = 8;
  const int n_routed = 6;
  SplitMix64 rng(0x5eed12345678ull);

  struct Shape {
    const char* label;
    int nb;   // blocks along dim (e.g. 5120 / QK: 160 for MXFP4 QK=32, 20 for Q4_K/IQ1_S QK=256)
    int lpb;  // lanes per block (4 for MXFP4/Q1_0, 16 for Q4_K/IQ1_S)
    int ks;   // ksplit (1 or 2)
    float xscale;
  };
  const Shape shapes[] = {
      {"mxfp4_ks1", 160, 4, 1, 0.5f},
      {"mxfp4_ks2", 160, 4, 2, 0.5f},
      {"q4k_ks1", 20, 16, 1, 0.5f},
      {"q4k_ks2", 20, 16, 2, 0.5f},
      {"clamp_ks1", 20, 16, 1, 40.f},
      {"clamp_ks2", 160, 4, 2, 40.f},
  };

  for (const Shape& sh : shapes) {
    std::vector<float> g_blk((size_t)sh.nb * sh.lpb);
    std::vector<float> u_blk((size_t)sh.nb * sh.lpb);
    std::vector<float> x_blk((size_t)n_tokens * sh.nb * sh.lpb);
    std::vector<float> wts((size_t)n_tokens * n_routed);
    for (float& v : g_blk) v = rng.next_f(0.5f);
    for (float& v : u_blk) v = rng.next_f(0.5f);
    for (float& v : x_blk) v = rng.next_f(sh.xscale);
    for (float& v : wts) v = std::fabs(rng.next_f(0.5f)) + 0.05f;

    const uint64_t single_pass_unpacks = 2ull * (uint64_t)sh.nb * (uint64_t)sh.lpb;

    for (uint32_t nu = 2; nu <= 8; nu++) {
      ms::q::UniqueGuDesc desc{};
      desc.n_uses = nu;
      for (uint32_t j = 0; j < nu; j++) {
        // Spread tokens across 0..7 and slots across 0..5 deterministically
        const uint32_t t = (j * 3u + nu) % (uint32_t)n_tokens;
        const uint32_t k = (j + 1u) % (uint32_t)n_routed;
        desc.tk[j] = (t << 4) | k;
      }

      const SimResult r4 = sim_uM_row<4>(desc, n_tokens, n_routed, sh.nb, sh.lpb, sh.ks, g_blk, u_blk, x_blk, wts);
      const SimResult r8 = sim_uM_row<8>(desc, n_tokens, n_routed, sh.nb, sh.lpb, sh.ks, g_blk, u_blk, x_blk, wts);
      const std::vector<float> rseq =
          sim_seq_row(desc, n_tokens, n_routed, sh.nb, sh.lpb, sh.ks, g_blk, u_blk, x_blk, wts);

      // Verify single-pass unpack count for MT=8 across all nu in 2..8 vs two passes for MT=4 when nu >= 5
      const uint64_t expect_passes_4 = (nu <= 4u) ? 1ull : 2ull;
      CHECK(r4.unpack_passes == expect_passes_4, "%s nu=%u MT=4 passes=%llu expected=%llu", sh.label, nu,
            (unsigned long long)r4.unpack_passes, (unsigned long long)expect_passes_4);
      CHECK(r8.unpack_passes == 1ull, "%s nu=%u MT=8 passes=%llu expected=1", sh.label, nu,
            (unsigned long long)r8.unpack_passes);
      CHECK(r8.unpack_calls == single_pass_unpacks, "%s nu=%u MT=8 unpack_calls=%llu expected=%llu", sh.label, nu,
            (unsigned long long)r8.unpack_calls, (unsigned long long)single_pass_unpacks);
      CHECK(r4.unpack_calls == expect_passes_4 * single_pass_unpacks, "%s nu=%u MT=4 unpack_calls=%llu expected=%llu",
            sh.label, nu, (unsigned long long)r4.unpack_calls,
            (unsigned long long)(expect_passes_4 * single_pass_unpacks));

      // Verify 0-ULP bit-exact equivalence across all output slots
      for (size_t i = 0; i < rseq.size(); i++) {
        CHECK(fbits(r8.h_row[i]) == fbits(r4.h_row[i]), "%s nu=%u slot=%zu MT=8 (0x%08x) != MT=4 (0x%08x)", sh.label,
              nu, i, fbits(r8.h_row[i]), fbits(r4.h_row[i]));
        CHECK(fbits(r8.h_row[i]) == fbits(rseq[i]), "%s nu=%u slot=%zu MT=8 (0x%08x) != seq (0x%08x)", sh.label, nu, i,
              fbits(r8.h_row[i]), fbits(rseq[i]));
      }
    }
  }
}

}  // namespace

int main() {
  test_layout_invariants();
  test_env_parsing();
  test_kernel_selection();
  test_single_pass_and_bit_exactness();
  printf("test_moe_verify_um8: %s\n", g_fails ? "FAILED" : "all checks OK");
  return g_fails ? 1 : 0;
}
