// Portable CPU-side quantization capability predicates, tile-override parsers, and shared kernel-name lookup helpers.
#include "core/env.hpp"
#include "kernels/quant.hpp"
#include "kernels/quant_support.hpp"
#include "core/env.hpp"

#include <algorithm>
#include <charconv>
#include <string_view>

#include <cerrno>
#include <cstdlib>
#include <string>

namespace ms::q {

namespace {

void skip_ws(std::string_view& sv) {
  while (!sv.empty() &&
         (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n' ||
          sv.front() == '\r' || sv.front() == '\v' || sv.front() == '\f')) {
    sv.remove_prefix(1);
  }
}

bool consume_literal(std::string_view& sv, std::string_view lit) {
  if (!sv.starts_with(lit)) return false;
  sv.remove_prefix(lit.size());
  return true;
}

bool parse_int(std::string_view& sv, int& out) {
  skip_ws(sv);
  int val = 0;
  const char* begin = sv.data();
  const char* end = begin + sv.size();
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc{}) return false;
  sv.remove_prefix(static_cast<size_t>(ptr - begin));
  out = val;
  return true;
}

}  // namespace

bool parse_mm_tile(std::string_view sv, MmTile& out) {
  int tm = 0, tn = 0, nbuf = 0;
  if (!parse_int(sv, tm) || !consume_literal(sv, "x") || !parse_int(sv, tn) ||
      !consume_literal(sv, "_b") || !parse_int(sv, nbuf)) {
    return false;
  }
  int nsg = (tm == 128 && tn == 128) ? 8 : 4;
  if (consume_literal(sv, "_s")) {
    int sg = 0;
    if (!parse_int(sv, sg)) return false;
    nsg = sg;
  }
  skip_ws(sv);
  if (!sv.empty()) return false;
  out = MmTile{tm, tn, nsg, nbuf};
  return true;
}

bool parse_moe_rk(std::string_view sv, MoeRKern& out) {
  int tm = 0, tn = 0, tk = 0, nsg = 0;
  if (!parse_int(sv, tm) || !consume_literal(sv, "x") || !parse_int(sv, tn) ||
      !consume_literal(sv, "k") || !parse_int(sv, tk) ||
      !consume_literal(sv, "s") || !parse_int(sv, nsg)) {
    return false;
  }
  skip_ws(sv);
  if (!sv.empty()) return false;
  out = MoeRKern{tm, tn, tk, nsg};
  return true;
}

namespace detail {

const char* kname(QType t) {
  switch (t) {
    case QType::F32: return "f32"; case QType::F16: return "f16"; case QType::BF16: return "bf16";
    case QType::Q4_0: return "q4_0"; case QType::Q8_0: return "q8_0";
    case QType::Q2_K: return "q2_k"; case QType::Q3_K: return "q3_k"; case QType::Q4_K: return "q4_k";
    case QType::Q5_K: return "q5_k"; case QType::Q6_K: return "q6_k";
    case QType::IQ1_S: return "iq1_s"; case QType::IQ1_M: return "iq1_m";
    case QType::IQ2_XXS: return "iq2_xxs"; case QType::IQ2_XS: return "iq2_xs"; case QType::IQ2_S: return "iq2_s";
    case QType::IQ3_XXS: return "iq3_xxs"; case QType::IQ3_S: return "iq3_s";
    case QType::MXFP4: return "mxfp4"; case QType::Q1_0: return "q1_0";
    default: return nullptr;
  }
}

const char* moe_routed_name(QType r) {
  switch (r) {
    case QType::IQ1_S: return "iq1_s";
    case QType::IQ1_M: return "iq1_m";
    case QType::IQ2_XXS: return "iq2_xxs";
    case QType::IQ2_XS: return "iq2_xs";
    case QType::IQ2_S: return "iq2_s";
    case QType::IQ3_XXS: return "iq3_xxs";
    case QType::IQ3_S: return "iq3_s";
    case QType::Q2_K: return "q2_k";
    case QType::Q3_K: return "q3_k";
    case QType::Q4_K: return "q4_k";
    case QType::MXFP4: return "mxfp4";
    case QType::Q1_0: return "q1_0";
    default: return nullptr;
  }
}

const char* moe_shared_name(QType s) {
  switch (s) {
    case QType::Q5_K: return "q5_k";
    case QType::Q6_K: return "q6_k";
    case QType::Q8_0: return "q8_0";
    case QType::BF16: return "bf16";
    default: return nullptr;
  }
}

const char* mm_moe_name(QType t) {
  switch (t) {
    case QType::IQ1_S: return "iq1_s"; case QType::IQ1_M: return "iq1_m";
    case QType::IQ2_XXS: return "iq2_xxs"; case QType::IQ2_XS: return "iq2_xs"; case QType::IQ2_S: return "iq2_s";
    case QType::IQ3_XXS: return "iq3_xxs"; case QType::IQ3_S: return "iq3_s";
    case QType::Q2_K: return "q2_k"; case QType::Q3_K: return "q3_k"; case QType::Q4_K: return "q4_k";
    case QType::Q5_K: return "q5_k"; case QType::Q6_K: return "q6_k"; case QType::Q8_0: return "q8_0";
    case QType::BF16: return "bf16"; case QType::MXFP4: return "mxfp4"; case QType::Q1_0: return "q1_0";
    default: return nullptr;
  }
}

int gpu_qk(QType t) { return block_elems(t) == 1 ? 256 : block_elems(t); }

int gpu_lpb(QType t) {
  switch (t) {
    case QType::F32: case QType::F16: case QType::BF16: return 32;
    case QType::Q4_0: case QType::Q8_0: case QType::MXFP4: case QType::Q1_0: return 4;
    case QType::IQ2_S: case QType::IQ3_XXS: case QType::IQ3_S: return 8;
    default: return 16;
  }
}

bool mxfp4_opt_env() { return env_int("MACSEEK_MXFP4_OPT", 0) != 0; }

MvCfg matvec_auto_cfg(QType t, int rows, int cols, bool mxfp4_opt) {
  MvCfg c;
  const int bpi = 32 / gpu_lpb(t);
  const int iters = (cols / gpu_qk(t) + bpi - 1) / bpi;
  if (t == QType::IQ2_S || t == QType::IQ3_XXS || t == QType::IQ3_S) {
    c.nr = rows >= 8192 ? 4 : rows >= 1024 ? 2 : 1; c.ks = 1; c.rsg = 2;
    return c;
  }
  if (t == QType::Q1_0) {
    c.nr = rows >= 1024 ? 4 : 1; c.ks = 1; c.rsg = rows >= 8192 ? 2 : 1;
    return c;
  }
  if (t == QType::MXFP4 && mxfp4_opt) {
    c.nr = rows >= 1024 ? 4 : 1; c.ks = 1; c.rsg = rows >= 8192 ? 2 : 1;
    return c;
  }
  if (t == QType::IQ1_S || t == QType::IQ1_M || t == QType::IQ2_XXS || t == QType::IQ2_XS) {  // ALU-bound decode
    c.nr = rows >= 1024 ? 4 : 1; c.ks = iters >= 8 ? 2 : 1; c.rsg = 2;
    return c;
  }
  if (t == QType::Q5_K || t == QType::Q4_K) {  // higher register pressure: fewer rows/sg keeps occupancy high (bench_qmatvec --sweep)
    if (cols <= 1536 && rows >= 8192) { c.nr = 2; c.rsg = 2; c.ks = 1; return c; }
    c.nr = 1;
    if (rows >= 65536 || (cols <= 2560 && rows >= 4096)) { c.ks = 1; c.rsg = 4; return c; }
    c.ks = iters >= 8 ? 4 : (iters >= 4 ? 2 : 1);
    c.rsg = std::max(1, 4 / c.ks);
    return c;
  }
  c.nr = rows >= 8192 ? 4 : rows >= 2048 ? 2 : 1;
  c.ks = 1;
  while (c.ks < 32 && c.ks * 2 <= iters && (c.ks < 8 || (long)rows / c.nr * c.ks < 4096)) c.ks *= 2;
  c.rsg = std::max(1, 8 / c.ks);
  return c;
}

MvCfg apply_matvec_cfg_overrides(MvCfg base, MvCfg explicit_cfg, MvCfg env_cfg) {
  if (explicit_cfg.nr) base.nr = explicit_cfg.nr;
  if (explicit_cfg.rsg) base.rsg = explicit_cfg.rsg;
  if (explicit_cfg.ks) base.ks = explicit_cfg.ks;
  if (env_cfg.nr) base.nr = env_cfg.nr;
  if (env_cfg.rsg) base.rsg = env_cfg.rsg;
  if (env_cfg.ks) base.ks = env_cfg.ks;
  return base;
}

}  // namespace detail

bool matvec_supported(QType t) { return detail::kname(t) != nullptr; }

bool matvec_exact_supported(QType t) {
  switch (t) {
    case QType::F32: case QType::F16: case QType::BF16: case QType::Q8_0:
    case QType::Q2_K: case QType::Q3_K: case QType::Q4_K: case QType::Q5_K: case QType::Q6_K:
    case QType::MXFP4: return true;
    default: return false;
  }
}

bool matmul_supported(QType t) { return detail::kname(t) != nullptr && t != QType::Q4_0; }

bool moe_routed_supported(QType t) { return detail::moe_routed_name(t) != nullptr && detail::mm_moe_name(t) != nullptr; }

bool moe_shared_supported(QType t) { return detail::moe_shared_name(t) != nullptr && detail::mm_moe_name(t) != nullptr; }

bool moe_prefill_deqq_opt_from_env() {
  return env_int("MACSEEK_MOEP_DEQQ_OPT", 0) != 0;
}

MoeRKern moe_prefill_rk(QType t, bool down, int cls, bool deqq_opt) {
  if (cls < 0 || cls >= kMoeTileCls) return MoeRKern{0, 0, 0, 0};
  static const char* envs[2][kMoeTileCls] = {
      {"MACSEEK_MOEP_RGU64", "MACSEEK_MOEP_RGU48", "MACSEEK_MOEP_RGU", "MACSEEK_MOEP_RGU16"},
      {"MACSEEK_MOEP_RD64", "MACSEEK_MOEP_RD48", "MACSEEK_MOEP_RD", "MACSEEK_MOEP_RD16"}};
  const bool is_1bit = (t == QType::IQ1_S || t == QType::IQ1_M || t == QType::Q1_0);
  const int tk_gu = (is_1bit || (deqq_opt && t == QType::MXFP4)) ? 64 : 32;
  const int tk_dn = (deqq_opt && (is_1bit || t == QType::MXFP4)) ? 64 : 32;
  static const MoeRKern dg[kMoeTileCls] = {{64, 16, 0, 4}, {48, 16, 0, 4}, {32, 32, 0, 4}, {16, 32, 0, 4}};
  static const MoeRKern dd[kMoeTileCls] = {{64, 32, 0, 4}, {48, 32, 0, 4}, {32, 64, 0, 4}, {16, 64, 0, 4}};
  MoeRKern d = down ? dd[cls] : dg[cls];
  if (d.tm) d.tk = down ? tk_dn : tk_gu;
  std::string v = env_str(envs[down ? 1 : 0][cls], "");
  if (v == "0") return MoeRKern{0, 0, 0, 0};
  if (!v.empty()) parse_moe_rk(v, d);
  return d;
}

bool moe_prefill_has_base(QType t) {
  return t == QType::IQ2_S || t == QType::IQ3_XXS || t == QType::IQ3_S || t == QType::Q1_0 ||
         t == QType::MXFP4 || t == QType::Q4_K || t == QType::Q3_K || t == QType::Q2_K;
}

size_t moe_prefill_tg_bytes(QType t, bool deqq_opt) {
  if (t == QType::IQ3_XXS) return 2048;
  if (t == QType::IQ2_S) return deqq_opt ? 2048 : 16;
  if (t == QType::IQ2_XXS || t == QType::IQ3_S) return 4096;
  if (t == QType::IQ2_XS) return 8192;
  return 16;
}

std::string moe_prefill_rname(const char* kind, const char* kn, QType t, const MoeRKern& k, bool deqq_opt) {
  std::string s = std::string(kind) + kn + "_" + std::to_string(k.tm) + "x" + std::to_string(k.tn) + "k" +
                  std::to_string(k.tk) + "s" + std::to_string(k.nsg);
  if (!deqq_opt && moe_prefill_has_base(t)) s += "_base";
  return s;
}

bool moe_gu_um8_from_env(bool dflt) {
  const char* v = std::getenv("MACSEEK_MOE_GU_UM8");
  if (!v || !*v) return dflt;
  errno = 0;
  char* end = nullptr;
  long parsed = std::strtol(v, &end, 10);
  if (errno == ERANGE || end == v || *end != '\0') return dflt;
  return parsed != 0;
}

bool moe_verify_use_um8(int n, bool um8_enabled) {
  return um8_enabled && n >= 5;
}

bool moe_verify_use_um8_tile(int n, uint32_t nu, bool um8_enabled) {
  return moe_verify_use_um8(n, um8_enabled) && nu >= 5u;
}

std::string moe_verify_um_kernel_name(QType t, bool mt8) {
  const char* r_gu = detail::moe_routed_name(t);
  if (!r_gu) return {};
  return std::string(mt8 ? "q_moe_gu_t_r_uM8_" : "q_moe_gu_t_r_uM_") + r_gu + "_r1";
}

}  // namespace ms::q
