// Portable CPU-side quantization capability predicates, tile-override parsers, and shared kernel-name lookup helpers.
#include "kernels/quant.hpp"
#include "kernels/quant_support.hpp"

#include <charconv>
#include <string_view>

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

}  // namespace ms::q
