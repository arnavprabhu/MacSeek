#pragma once
// Portable CPU-side parsers for quant environment tile overrides (shared by quant.mm and CPU tests).
#include <string_view>

namespace ms::q {

// Fused matmul dequant-tile shape from MACSEEK_MM_TILE ("TMxTN_bNB[_sNSG]").
struct MmTile {
  int tm, tn, nsg, nbuf;
};
bool parse_mm_tile(std::string_view sv, MmTile& out);

// MoE prefill register-path shape from MACSEEK_MOEP_{RGU,RD}* ("TMxTNkTKsNSG").
struct MoeRKern {
  int tm = 0, tn = 0, tk = 0, nsg = 0;
  bool operator==(const MoeRKern&) const = default;
};
bool parse_moe_rk(std::string_view sv, MoeRKern& out);

}  // namespace ms::q
