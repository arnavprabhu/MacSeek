#pragma once
// Quant type ids and block geometry (plain C++, no Metal). Values match ggml_type ids so GGUF type fields map 1:1.
#include <cstddef>
#include <cstdint>
#include <string>

namespace ms::q {

enum class QType : int {
  F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XXS = 16,
  IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ1_M = 29, BF16 = 30, MXFP4 = 39,
  Q1_0 = 41,
};

// elements per block (dense types report 1) and bytes per block
inline int block_elems(QType t) {
  switch (t) {
    case QType::F32: case QType::F16: case QType::BF16: return 1;
    case QType::Q4_0: case QType::Q8_0: case QType::IQ4_NL: case QType::MXFP4: return 32;
    case QType::Q1_0: return 128;
    default: return 256;
  }
}
inline size_t block_bytes(QType t) {
  switch (t) {
    case QType::F32: return 4;
    case QType::F16: case QType::BF16: return 2;
    case QType::Q4_0: return 18;
    case QType::Q8_0: return 34;
    case QType::Q2_K: return 84;
    case QType::Q3_K: return 110;
    case QType::Q4_K: return 144;
    case QType::Q5_K: return 176;
    case QType::Q6_K: return 210;
    case QType::IQ2_XXS: return 66;
    case QType::IQ2_XS: return 74;
    case QType::IQ3_XXS: return 98;
    case QType::IQ3_S: return 110;
    case QType::IQ2_S: return 82;
    case QType::IQ1_S: return 50;
    case QType::IQ4_NL: return 18;
    case QType::IQ1_M: return 56;
    case QType::MXFP4: return 17;
    case QType::Q1_0: return 18;
  }
  return 0;
}
inline size_t row_bytes(QType t, int64_t cols) { return (size_t)(cols / block_elems(t)) * block_bytes(t); }
inline const char* type_name(QType t) {
  switch (t) {
    case QType::F32: return "F32"; case QType::F16: return "F16"; case QType::BF16: return "BF16";
    case QType::Q4_0: return "Q4_0"; case QType::Q8_0: return "Q8_0"; case QType::Q2_K: return "Q2_K"; case QType::Q3_K: return "Q3_K";
    case QType::Q4_K: return "Q4_K"; case QType::Q5_K: return "Q5_K"; case QType::Q6_K: return "Q6_K";
    case QType::IQ2_XXS: return "IQ2_XXS"; case QType::IQ2_XS: return "IQ2_XS"; case QType::IQ2_S: return "IQ2_S";
    case QType::IQ3_XXS: return "IQ3_XXS"; case QType::IQ3_S: return "IQ3_S"; case QType::IQ1_S: return "IQ1_S";
    case QType::IQ4_NL: return "IQ4_NL"; case QType::IQ1_M: return "IQ1_M"; case QType::MXFP4: return "MXFP4";
    case QType::Q1_0: return "Q1_0";
  }
  return "?";
}

// Prefill MoE register-path tile class count and launch shape.
constexpr int kMoeTileCls = 4;
struct MoeRKern {
  int tm = 0, tn = 0, tk = 0, nsg = 0;
  bool operator==(const MoeRKern&) const = default;
};

// Portable prefill MoE register-path dispatch helpers (implemented in quant_support.cpp).
bool moe_prefill_deqq_opt_from_env();
MoeRKern moe_prefill_rk(QType t, bool down, int cls, bool deqq_opt);
bool moe_prefill_has_base(QType t);
size_t moe_prefill_tg_bytes(QType t, bool deqq_opt);
std::string moe_prefill_rname(const char* kind, const char* kn, QType t, const MoeRKern& k, bool deqq_opt);

}  // namespace ms::q
