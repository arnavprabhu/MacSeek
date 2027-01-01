#pragma once
// Portable parallel mmproj tensor loader and bit-exact weight conversion kernels (no Metal / Objective-C++).
// Compiled into `macseek_core` and unit-tested under the `cpu` CTest label on Linux and macOS.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "gguf/gguf.hpp"

namespace ms::ds41 {

enum class VisionTargetFormat : uint8_t {
  F32 = 0,
  BF16 = 1,
};

struct VisionTensorLoadDesc {
  VisionTargetFormat target = VisionTargetFormat::F32;
  int fd = -1;
  uint64_t offset = 0;
  size_t nelements = 0;
  GType type = GType::F32;
  void* dst = nullptr;
  std::string name;
};

// Fixed chunk sizes used by `load_vision_tensors_parallel` (~2-2.125 MiB per worker scratch).
inline constexpr size_t kVisionLoadChunkQ8Blocks = 65536;    // 65,536 * 34 B = 2,228,224 B
inline constexpr size_t kVisionLoadChunk16Elems  = 1048576;  // 1,048,576 * 2 B = 2,097,152 B
inline constexpr size_t kVisionLoadChunk32Elems  = 524288;   // 524,288 * 4 B = 2,097,152 B

// Exact IEEE-754 binary16 -> binary32 conversion.
inline float f16_to_f32(uint16_t h) {
#if defined(__FLT16_MANT_DIG__)
  return static_cast<float>(std::bit_cast<_Float16>(h));
#else
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      f = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    if (mant == 0) {
      f = sign | 0x7F800000u;
    } else {
      // Quiet NaN while preserving payload bits.
      f = sign | 0x7FC00000u | (mant << 13);
    }
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &f, 4);
  return out;
#endif
}

// Exact F32 -> BF16 round-to-nearest-even preserving NaN bit patterns.
inline uint16_t f32_to_bf16_bits(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  if ((u & 0x7FFFFFFFu) <= 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// 128 KiB static lookup table mapping all 65,536 F16 bit patterns to exact BF16 bit patterns.
const uint16_t* f16_to_bf16_lut();

// Bit-exact conversion kernels matching the scalar reference.
void convert_f16_to_bf16(const uint16_t* src, uint16_t* dst, size_t n);
void convert_q8_0_to_bf16(const uint8_t* src, uint16_t* dst, size_t nblocks);
void convert_f32_to_bf16(const float* src, uint16_t* dst, size_t n);
void convert_bf16_to_f32(const uint16_t* src, float* dst, size_t n);
void convert_f16_to_f32(const uint16_t* src, float* dst, size_t n);

// Validate tensor presence, element count, supported GType, and Q8_0 block alignment, populating `out`.
bool prepare_vision_tensor_desc(const Gguf& g, const std::string& name, size_t expected_nel,
                                VisionTargetFormat target, void* dst, VisionTensorLoadDesc& out,
                                std::string* err = nullptr);

// Read and convert all validated vision tensors across a bounded worker pool (up to 8 threads by default;
// pass `max_threads > 0` to override). Skips spawning threads when chunk count <= 1 or thread count <= 1.
// On read failure, stops claiming new chunks and returns `"mmproj read failed on " + name` for the earliest
// failing tensor index after joining all workers. Worker scratch buffers are allocated on the calling thread
// and worker exceptions are caught; allocation or thread-start failure returns false with an error after
// cleanly joining any already-started workers.
bool load_vision_tensors_parallel(const std::vector<VisionTensorLoadDesc>& descs,
                                  std::string* err = nullptr,
                                  size_t max_threads = 0);

}  // namespace ms::ds41
