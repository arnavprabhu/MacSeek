// Portable CPU unit tests for ms::decode_base64_bounded (src/core/base64.{hpp,cpp}).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "core/base64.hpp"

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                              \
    }                                                                            \
  } while (0)

namespace {

std::vector<uint8_t> bytes_of(std::string_view s) {
  return std::vector<uint8_t>(s.begin(), s.end());
}

std::string encode_base64(const std::vector<uint8_t>& data, bool url_safe = false, bool padded = true) {
  const char* alpha = url_safe ? "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
                               : "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((data.size() + 2) / 3) * 4);
  for (size_t i = 0; i < data.size(); i += 3) {
    const uint32_t b0 = data[i];
    const uint32_t b1 = (i + 1 < data.size()) ? data[i + 1] : 0;
    const uint32_t b2 = (i + 2 < data.size()) ? data[i + 2] : 0;
    const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(alpha[(triple >> 18) & 0x3Fu]);
    out.push_back(alpha[(triple >> 12) & 0x3Fu]);
    if (i + 1 < data.size()) {
      out.push_back(alpha[(triple >> 6) & 0x3Fu]);
    } else if (padded) {
      out.push_back('=');
    }
    if (i + 2 < data.size()) {
      out.push_back(alpha[triple & 0x3Fu]);
    } else if (padded) {
      out.push_back('=');
    }
  }
  return out;
}

void test_valid_standard_and_urlsafe() {
  std::vector<uint8_t> out;
  bool over = true;

  // RFC 4648 test vectors (non-empty).
  struct Case {
    std::string_view b64;
    std::string_view expected;
  };
  const Case cases[] = {
      {"Zg==", "f"},
      {"Zm8=", "fo"},
      {"Zm9v", "foo"},
      {"Zm9vYg==", "foob"},
      {"Zm9vYmE=", "fooba"},
      {"Zm9vYmFy", "foobar"},
      {"SGVsbG8sIFdvcmxkIQ==", "Hello, World!"},
  };
  for (const auto& c : cases) {
    over = true;
    out = {0xAA, 0xBB};
    CHECK(ms::decode_base64_bounded(c.b64, out, 64, &over));
    CHECK(!over);
    CHECK(out == bytes_of(c.expected));
  }

  // Standard (+/) and URL-safe (-_) alphabet bytes: 0xFB, 0xFF, 0xBF -> "+/+/" and "-_-_"
  const std::vector<uint8_t> special_bytes = {0xFB, 0xFF, 0xBF, 0xF8, 0x3E, 0xFF};
  const std::string std_enc = encode_base64(special_bytes, /*url_safe=*/false, /*padded=*/true);
  const std::string url_enc = encode_base64(special_bytes, /*url_safe=*/true, /*padded=*/true);
  CHECK(std_enc.find('+') != std::string::npos && std_enc.find('/') != std::string::npos);
  CHECK(url_enc.find('-') != std::string::npos && url_enc.find('_') != std::string::npos);

  CHECK(ms::decode_base64_bounded(std_enc, out, 64, &over));
  CHECK(!over && out == special_bytes);

  CHECK(ms::decode_base64_bounded(url_enc, out, 64, &over));
  CHECK(!over && out == special_bytes);

  // Full 0x00..0xFF round-trip across all lengths mod 3 (256, 255, 254).
  for (size_t len : {size_t{256}, size_t{255}, size_t{254}}) {
    std::vector<uint8_t> all_bytes(len);
    for (size_t i = 0; i < len; ++i) all_bytes[i] = static_cast<uint8_t>(i & 0xFFu);
    for (bool url_safe : {false, true}) {
      for (bool padded : {true, false}) {
        const std::string enc = encode_base64(all_bytes, url_safe, padded);
        CHECK(ms::decode_base64_bounded(enc, out, len, &over));
        CHECK(!over && out == all_bytes);
      }
    }
  }
}

void test_unpadded_and_whitespace() {
  std::vector<uint8_t> out;
  bool over = true;

  // Unpadded endings for quantum 2 (1 byte) and quantum 3 (2 bytes).
  CHECK(ms::decode_base64_bounded("Zg", out, 16, &over));
  CHECK(!over && out == bytes_of("f"));

  CHECK(ms::decode_base64_bounded("Zm8", out, 16, &over));
  CHECK(!over && out == bytes_of("fo"));

  CHECK(ms::decode_base64_bounded("SGVsbG8sIFdvcmxkIQ", out, 32, &over));
  CHECK(!over && out == bytes_of("Hello, World!"));

  // ASCII whitespace (' ', '\t', '\n', '\r') allowed anywhere, including before/between/after padding.
  CHECK(ms::decode_base64_bounded(" \t\r\n Z m 9 \n v \r\n Y m E \t = \r\n ", out, 16, &over));
  CHECK(!over && out == bytes_of("fooba"));

  CHECK(ms::decode_base64_bounded("\nZg =\t=\r", out, 16, &over));
  CHECK(!over && out == bytes_of("f"));

  // Non-ignored control characters (\v, \f, \0) and high bytes (>= 0x80) are rejected.
  const std::vector<std::string> bad_ws = {
      std::string("Zm9v\v"),
      std::string("Zm9v\f"),
      std::string("Zm9v\0", 5),
      std::string("Zm9v\x80"),
      std::string("Zm9v\xFF"),
  };
  for (const auto& s : bad_ws) {
    over = true;
    out = {1, 2, 3};
    CHECK(!ms::decode_base64_bounded(s, out, 16, &over));
    CHECK(!over && out.empty());
  }
}

void test_empty_and_malformed() {
  std::vector<uint8_t> out;
  bool over = true;

  // Empty and whitespace-only inputs are rejected (empty output returns false).
  for (std::string_view empty_in : {"", " ", "\t\r\n ", "\n\n"}) {
    over = true;
    out = {0x42};
    CHECK(!ms::decode_base64_bounded(empty_in, out, 16, &over));
    CHECK(!over && out.empty());
  }

  // Malformed padding, mid-stream padding, 1-char remainders, invalid chars, and non-zero trailing bits.
  const std::vector<std::string> bad_inputs = {
      "=",         // padding only
      "==",        // padding only
      "===",       // >2 padding chars
      "====",      // >2 padding chars
      "AA==AAAA",  // mid-stream padding
      "AA=A",      // mid-stream padding
      "AA==!",     // trailing garbage after padding
      "AA==xyz",   // trailing base64 chars after padding
      "AA=",       // invalid padding count (quantum 2, pad 1)
      "AAA==",     // invalid padding count (quantum 3, pad 2)
      "AAAA=",     // extra padding on complete quantum
      "AAAA==",    // extra padding on complete quantum
      "A===",      // >2 padding chars
      "A==",       // 1-char remainder with padding
      "A=",        // 1-char remainder with padding
      "A",         // 1-char trailing remainder
      "AAAAA",     // 1-char trailing remainder after full quantum
      "AB==",      // non-zero trailing bits in 2-char quantum (low 4 bits != 0)
      "AB",        // non-zero trailing bits in unpadded 2-char quantum
      "AP==",      // non-zero trailing bits in 2-char quantum (low 4 bits = 0x0F)
      "AAB=",      // non-zero trailing bits in 3-char quantum (low 2 bits != 0)
      "AAB",       // non-zero trailing bits in unpadded 3-char quantum
      "AAD=",      // non-zero trailing bits in 3-char quantum (low 2 bits = 0x03)
      "Zm9*",      // invalid character in quantum
      "Zm9$",      // invalid character in quantum
  };
  for (const auto& bad : bad_inputs) {
    over = true;
    out = {0xDE, 0xAD};
    CHECK(!ms::decode_base64_bounded(bad, out, 64, &over));
    CHECK(!over);
    CHECK(out.empty());
  }
}

void test_max_bytes_and_over_budget() {
  std::vector<uint8_t> out;
  bool over = false;

  // 1. Full 4-char quantum (3 bytes): exact fit succeeds, max_bytes - 1 sets over_budget.
  CHECK(ms::decode_base64_bounded("Zm9v", out, 3, &over));
  CHECK(!over && out == bytes_of("foo"));

  out = {0x11};
  over = false;
  CHECK(!ms::decode_base64_bounded("Zm9v", out, 2, &over));
  CHECK(over && out.empty());

  // 2. Quantum 2 tail (4 bytes total = 3 + 1): exact fit succeeds, max_bytes = 3 sets over_budget.
  CHECK(ms::decode_base64_bounded("Zm9vYg==", out, 4, &over));
  CHECK(!over && out == bytes_of("foob"));

  out = {0x22};
  over = false;
  CHECK(!ms::decode_base64_bounded("Zm9vYg==", out, 3, &over));
  CHECK(over && out.empty());

  // 3. Quantum 3 tail (5 bytes total = 3 + 2): exact fit succeeds, max_bytes = 4 sets over_budget.
  CHECK(ms::decode_base64_bounded("Zm9vYmE=", out, 5, &over));
  CHECK(!over && out == bytes_of("fooba"));

  out = {0x33};
  over = false;
  CHECK(!ms::decode_base64_bounded("Zm9vYmE=", out, 4, &over));
  CHECK(over && out.empty());

  // 4. max_bytes == 0: valid non-empty inputs set over_budget; empty/malformed do not.
  for (std::string_view valid : {"Zg==", "Zm8=", "Zm9v"}) {
    over = false;
    out = {0x44};
    CHECK(!ms::decode_base64_bounded(valid, out, 0, &over));
    CHECK(over && out.empty());
  }
  over = true;
  CHECK(!ms::decode_base64_bounded("", out, 0, &over));
  CHECK(!over && out.empty());

  over = true;
  CHECK(!ms::decode_base64_bounded("A", out, 0, &over));
  CHECK(!over && out.empty());

  // 5. nullptr over_budget parameter works safely on both success and over-budget failure.
  CHECK(ms::decode_base64_bounded("Zm9v", out, 3));
  CHECK(out == bytes_of("foo"));
  CHECK(!ms::decode_base64_bounded("Zm9v", out, 2));
  CHECK(out.empty());
}

}  // namespace

int main() {
  test_valid_standard_and_urlsafe();
  test_unpadded_and_whitespace();
  test_empty_and_malformed();
  test_max_bytes_and_over_budget();
  printf("test_base64: ALL PASSED\n");
  return 0;
}
