#include "model/vision_pipeline.hpp"

#include <cstring>

namespace ms::ds41 {

namespace {

constexpr uint64_t kP1 = 11400714785074694791ull;
constexpr uint64_t kP2 = 14029467366897019727ull;
constexpr uint64_t kP3 = 1609587929392839161ull;
constexpr uint64_t kP4 = 9650029242287828579ull;
constexpr uint64_t kP5 = 2870177450012600261ull;

inline uint64_t rotl64(uint64_t x, int r) {
  return (x << r) | (x >> (64 - r));
}

inline uint64_t round64(uint64_t acc, uint64_t input) {
  acc ^= input * kP2;
  acc = rotl64(acc, 31);
  acc *= kP1;
  return acc;
}

inline uint64_t avalanche64(uint64_t h) {
  h ^= h >> 33;
  h *= kP2;
  h ^= h >> 29;
  h *= kP3;
  h ^= h >> 32;
  return h;
}

}  // namespace

void hash128_bytes(const uint8_t* data, size_t len, uint64_t& out_lo, uint64_t& out_hi) {
  uint64_t v0 = kP1 + kP2;
  uint64_t v1 = kP2;
  uint64_t v2 = 0;
  uint64_t v3 = 0ull - kP1;

  const uint8_t* p = data;
  size_t n = data ? len : 0;

  while (n >= 32) {
    uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
    std::memcpy(&w0, p + 0, 8);
    std::memcpy(&w1, p + 8, 8);
    std::memcpy(&w2, p + 16, 8);
    std::memcpy(&w3, p + 24, 8);
    v0 = round64(v0, w0);
    v1 = round64(v1, w1);
    v2 = round64(v2, w2);
    v3 = round64(v3, w3);
    p += 32;
    n -= 32;
  }
  if (n >= 8) {
    uint64_t w = 0;
    std::memcpy(&w, p, 8);
    v0 = round64(v0, w);
    p += 8;
    n -= 8;
  }
  if (n >= 8) {
    uint64_t w = 0;
    std::memcpy(&w, p, 8);
    v1 = round64(v1, w);
    p += 8;
    n -= 8;
  }
  if (n >= 8) {
    uint64_t w = 0;
    std::memcpy(&w, p, 8);
    v2 = round64(v2, w);
    p += 8;
    n -= 8;
  }
  while (n > 0) {
    v3 ^= static_cast<uint64_t>(*p++) * kP5;
    v3 = rotl64(v3, 11) * kP1;
    n--;
  }

  uint64_t lo = rotl64(v0, 1) + rotl64(v1, 7) + rotl64(v2, 12) + rotl64(v3, 18);
  lo ^= static_cast<uint64_t>(len);
  lo = avalanche64(lo);

  uint64_t hi = (rotl64(v0, 23) ^ rotl64(v1, 31)) + (rotl64(v2, 41) ^ rotl64(v3, 53));
  hi ^= (static_cast<uint64_t>(len) * kP4) ^ kP5;
  hi ^= rotl64(lo, 17);
  hi = avalanche64(hi);

  out_lo = lo;
  out_hi = hi;
}

bool VisionPixelBudget::can_fit(uint64_t pixels, std::string* err, bool* over_budget) const {
  if (pixels > remaining_) {
    if (over_budget) *over_budget = true;
    if (err) {
      *err = "total decoded image pixels in request exceed vision budget (" +
             std::to_string(max_pixels_) + " max pixels)";
    }
    return false;
  }
  return true;
}

bool VisionPixelBudget::reserve(uint64_t pixels, std::string* err, bool* over_budget) {
  if (!can_fit(pixels, err, over_budget)) return false;
  remaining_ -= pixels;
  return true;
}

bool VisionPixelBudget::adjust_after_decode(uint64_t reserved_pixels, uint64_t decoded_pixels, std::string* err,
                                            bool* over_budget) {
  if (decoded_pixels <= reserved_pixels) return true;
  const uint64_t extra = decoded_pixels - reserved_pixels;
  if (extra > remaining_) {
    if (over_budget) *over_budget = true;
    if (err) {
      *err = "total decoded image pixels in request exceed vision budget (" +
             std::to_string(max_pixels_) + " max pixels)";
    }
    return false;
  }
  remaining_ -= extra;
  return true;
}

}  // namespace ms::ds41
