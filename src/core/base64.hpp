#pragma once
// Pure C++20 strict Base64 decoder with upper output byte bound.
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace ms {

// Strict Base64 decoder with upper byte bound.
// Ignores ASCII whitespace (' ', '\t', '\n', '\r') and supports both standard (+/) and URL-safe (-_) alphabets,
// as well as padded and unpadded endings. Rejects invalid characters, invalid padding counts, mid-stream padding,
// 1-char trailing remainders, non-zero trailing padding bits, empty decoded output, and payloads exceeding
// `max_bytes`. Always clears `out` on failure, and sets `*over_budget = true` (when non-null) iff `max_bytes`
// was exceeded.
bool decode_base64_bounded(std::string_view src, std::vector<uint8_t>& out, size_t max_bytes,
                           bool* over_budget = nullptr);

}  // namespace ms
