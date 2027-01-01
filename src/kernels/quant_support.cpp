// Portable CPU-side quantization capability predicates and shared kernel-name lookup helpers.
#include "core/env.hpp"
#include "kernels/quant.hpp"

#include <cstdio>

namespace ms::q {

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
  return env_int("MACSEEK_MOEP_DEQQ_OPT", 1) != 0;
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
  if (!v.empty()) std::sscanf(v.c_str(), "%dx%dk%ds%d", &d.tm, &d.tn, &d.tk, &d.nsg);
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

}  // namespace ms::q
