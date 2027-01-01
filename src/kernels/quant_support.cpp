// Portable CPU-side quantization capability predicates and shared kernel-name lookup helpers.
#include "kernels/quant.hpp"

#include <cerrno>
#include <cstdlib>
#include <string>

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
