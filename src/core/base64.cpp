#include "core/base64.hpp"

#include <algorithm>

namespace ms {

bool decode_base64_bounded(std::string_view src, std::vector<uint8_t>& out, size_t max_bytes, bool* over_budget) {
  static const int8_t kLut[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-2,-2,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-3,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
  if (over_budget) *over_budget = false;
  out.clear();
  const size_t est_bytes = (src.size() / 4) * 3 + 3;
  out.reserve(std::min(est_bytes, max_bytes));
  uint32_t val = 0;
  int quantum = 0;
  int pad = 0;
  for (unsigned char c : src) {
    int8_t d = kLut[c];
    if (d == -2) continue;  // whitespace
    if (d == -3) {          // '=' padding
      pad++;
      if (pad > 2) {
        out.clear();
        return false;
      }
      continue;
    }
    if (d < 0 || pad > 0) {
      out.clear();
      return false;
    }
    val = (val << 6) | (uint32_t)d;
    quantum++;
    if (quantum == 4) {
      if (out.size() + 3 > max_bytes) {
        out.clear();
        if (over_budget) *over_budget = true;
        return false;
      }
      out.push_back((uint8_t)((val >> 16) & 0xFFu));
      out.push_back((uint8_t)((val >> 8) & 0xFFu));
      out.push_back((uint8_t)(val & 0xFFu));
      val = 0;
      quantum = 0;
    }
  }
  if (quantum == 0) {
    if (pad != 0) {
      out.clear();
      return false;
    }
  } else if (quantum == 1) {
    out.clear();
    return false;
  } else if (quantum == 2) {
    if ((pad != 0 && pad != 2) || (val & 0x0Fu) != 0) {
      out.clear();
      return false;
    }
    if (out.size() + 1 > max_bytes) {
      out.clear();
      if (over_budget) *over_budget = true;
      return false;
    }
    out.push_back((uint8_t)((val >> 4) & 0xFFu));
  } else if (quantum == 3) {
    if ((pad != 0 && pad != 1) || (val & 0x03u) != 0) {
      out.clear();
      return false;
    }
    if (out.size() + 2 > max_bytes) {
      out.clear();
      if (over_budget) *over_budget = true;
      return false;
    }
    out.push_back((uint8_t)((val >> 10) & 0xFFu));
    out.push_back((uint8_t)((val >> 2) & 0xFFu));
  }
  return !out.empty();
}

}  // namespace ms
