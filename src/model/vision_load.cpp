#include "model/vision_load.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <thread>

namespace ms::ds41 {

const uint16_t* f16_to_bf16_lut() {
  static const std::array<uint16_t, 65536> kLut = [] {
    std::array<uint16_t, 65536> t{};
    for (uint32_t h = 0; h < 65536u; ++h) {
      t[h] = f32_to_bf16_bits(f16_to_f32(static_cast<uint16_t>(h)));
    }
    return t;
  }();
  return kLut.data();
}

void convert_f16_to_bf16(const uint16_t* src, uint16_t* dst, size_t n) {
  const uint16_t* lut = f16_to_bf16_lut();
  for (size_t i = 0; i < n; ++i) {
    dst[i] = lut[src[i]];
  }
}

void convert_q8_0_to_bf16(const uint8_t* src, uint16_t* dst, size_t nblocks) {
  const uint8_t* p = src;
  for (size_t b = 0; b < nblocks; ++b, p += 34) {
    uint16_t d_bits;
    std::memcpy(&d_bits, p, 2);
    const float d = f16_to_f32(d_bits);
    const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
    uint16_t* out = dst + b * 32;
    if ((d_bits & 0x7C00u) != 0x7C00u) {
      // Finite FP16 scale: |d * qs[i]| <= 65504 * 128 < FLT_MAX, so every product is finite.
      // Branchless round-to-nearest-even is bit-exact with `f32_to_bf16_bits`.
      for (int i = 0; i < 32; ++i) {
        const float v = d * static_cast<float>(qs[i]);
        uint32_t u;
        std::memcpy(&u, &v, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        out[i] = static_cast<uint16_t>(u >> 16);
      }
    } else {
      // Inf or NaN scale: preserve exact NaN/Inf handling via reference helper.
      for (int i = 0; i < 32; ++i) {
        out[i] = f32_to_bf16_bits(d * static_cast<float>(qs[i]));
      }
    }
  }
}

void convert_f32_to_bf16(const float* src, uint16_t* dst, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    dst[i] = f32_to_bf16_bits(src[i]);
  }
}

void convert_bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    const uint32_t u = static_cast<uint32_t>(src[i]) << 16;
    std::memcpy(&dst[i], &u, 4);
  }
}

void convert_f16_to_f32(const uint16_t* src, float* dst, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    dst[i] = f16_to_f32(src[i]);
  }
}

namespace {

bool validate_desc_type_and_align(const std::string& name, VisionTargetFormat target, GType type,
                                  size_t nelements, std::string* err) {
  if (target == VisionTargetFormat::F32) {
    if (type == GType::F32 || type == GType::BF16 || type == GType::F16) return true;
    if (err) *err = "mmproj unsupported tensor type on " + name;
    return false;
  }
  // VisionTargetFormat::BF16
  if (type == GType::BF16 || type == GType::F32 || type == GType::F16) return true;
  if (type == GType::Q8_0) {
    if (nelements % 32 != 0) {
      if (err) *err = "mmproj Q8_0 tensor size not block-aligned on " + name;
      return false;
    }
    return true;
  }
  if (err) *err = "mmproj unsupported tensor type on " + name;
  return false;
}

struct LoadChunk {
  size_t desc_idx = 0;
  uint64_t file_off = 0;
  size_t src_bytes = 0;
  size_t count = 0;  // blocks for Q8_0, elements for all other types
  void* dst = nullptr;
  bool needs_scratch = false;
};

}  // namespace

bool prepare_vision_tensor_desc(const Gguf& g, const std::string& name, size_t expected_nel,
                                VisionTargetFormat target, void* dst, VisionTensorLoadDesc& out,
                                std::string* err) {
  const TensorInfo* ti = g.find(name);
  if (!ti) {
    if (err) *err = "mmproj missing tensor: " + name;
    return false;
  }
  const int64_t nel = ti->nelements();
  if (nel < 0 || static_cast<size_t>(nel) != expected_nel) {
    if (err) *err = "mmproj tensor size mismatch on " + name;
    return false;
  }
  if (!validate_desc_type_and_align(name, target, ti->type, expected_nel, err)) {
    return false;
  }
  out.target = target;
  out.fd = g.fd(ti->split);
  out.offset = ti->offset;
  out.nelements = expected_nel;
  out.type = ti->type;
  out.dst = dst;
  out.name = name;
  return true;
}

bool load_vision_tensors_parallel(const std::vector<VisionTensorLoadDesc>& descs,
                                  std::string* err,
                                  size_t max_threads) {
  // Validate all descriptors upfront before building chunks or spawning threads.
  for (const auto& d : descs) {
    if (!validate_desc_type_and_align(d.name, d.target, d.type, d.nelements, err)) {
      return false;
    }
    if (d.nelements > 0 && d.dst == nullptr) {
      if (err) *err = "mmproj null destination buffer on " + d.name;
      return false;
    }
  }

  std::vector<LoadChunk> chunks;
  chunks.reserve(descs.size());
  size_t max_scratch_bytes = 0;
  bool uses_f16_to_bf16 = false;

  for (size_t di = 0; di < descs.size(); ++di) {
    const auto& d = descs[di];
    if (d.nelements == 0) continue;

    if (d.target == VisionTargetFormat::BF16 && d.type == GType::Q8_0) {
      const size_t total_blocks = d.nelements / 32;
      auto* dst_base = static_cast<uint16_t*>(d.dst);
      for (size_t b = 0; b < total_blocks; b += kVisionLoadChunkQ8Blocks) {
        const size_t cnt = std::min(kVisionLoadChunkQ8Blocks, total_blocks - b);
        const size_t bytes = cnt * 34;
        chunks.push_back(LoadChunk{
            di,
            d.offset + static_cast<uint64_t>(b) * 34ull,
            bytes,
            cnt,
            dst_base + b * 32,
            true,
        });
        max_scratch_bytes = std::max(max_scratch_bytes, bytes);
      }
    } else if (d.type == GType::F32) {
      const bool direct = (d.target == VisionTargetFormat::F32);
      auto* dst_bytes = static_cast<uint8_t*>(d.dst);
      const size_t dst_elem_bytes = direct ? 4 : 2;
      for (size_t e = 0; e < d.nelements; e += kVisionLoadChunk32Elems) {
        const size_t cnt = std::min(kVisionLoadChunk32Elems, d.nelements - e);
        const size_t bytes = cnt * 4;
        chunks.push_back(LoadChunk{
            di,
            d.offset + static_cast<uint64_t>(e) * 4ull,
            bytes,
            cnt,
            dst_bytes + e * dst_elem_bytes,
            !direct,
        });
        if (!direct) max_scratch_bytes = std::max(max_scratch_bytes, bytes);
      }
    } else {
      // F16 or BF16 source (2 bytes/element).
      const bool direct = (d.target == VisionTargetFormat::BF16 && d.type == GType::BF16);
      if (d.target == VisionTargetFormat::BF16 && d.type == GType::F16) {
        uses_f16_to_bf16 = true;
      }
      auto* dst_bytes = static_cast<uint8_t*>(d.dst);
      const size_t dst_elem_bytes = (d.target == VisionTargetFormat::F32) ? 4 : 2;
      for (size_t e = 0; e < d.nelements; e += kVisionLoadChunk16Elems) {
        const size_t cnt = std::min(kVisionLoadChunk16Elems, d.nelements - e);
        const size_t bytes = cnt * 2;
        chunks.push_back(LoadChunk{
            di,
            d.offset + static_cast<uint64_t>(e) * 2ull,
            bytes,
            cnt,
            dst_bytes + e * dst_elem_bytes,
            !direct,
        });
        if (!direct) max_scratch_bytes = std::max(max_scratch_bytes, bytes);
      }
    }
  }

  if (chunks.empty()) return true;

  if (uses_f16_to_bf16) {
    (void)f16_to_bf16_lut();
  }

  const size_t hw = std::thread::hardware_concurrency();
  const size_t pool_cap = (max_threads > 0) ? max_threads : std::min<size_t>(8, std::max<size_t>(1, hw));
  const size_t n_threads = std::min(chunks.size(), std::max<size_t>(1, pool_cap));

  constexpr size_t kNoFail = std::numeric_limits<size_t>::max();

  // Pre-allocate one reusable uninitialized scratch buffer per worker on the main thread before
  // spawning any threads. Allocation failure is reported cleanly instead of throwing inside a
  // std::thread (which would call std::terminate).
  std::vector<std::unique_ptr<uint8_t[]>> scratches(n_threads);
  if (max_scratch_bytes > 0) {
    for (size_t t = 0; t < n_threads; ++t) {
      scratches[t].reset(new (std::nothrow) uint8_t[max_scratch_bytes]);
      if (!scratches[t]) {
        if (err) *err = "mmproj worker scratch allocation failed";
        return false;
      }
    }
  }

  std::atomic<size_t> next_chunk{0};
  std::atomic<size_t> first_fail_desc{kNoFail};
  std::atomic<bool> abort{false};
  std::atomic<bool> worker_exception{false};

  auto record_fail = [&](size_t desc_idx) {
    size_t cur = first_fail_desc.load(std::memory_order_relaxed);
    while (desc_idx < cur &&
           !first_fail_desc.compare_exchange_weak(cur, desc_idx, std::memory_order_relaxed)) {
    }
  };

  auto worker = [&](size_t worker_idx) {
    uint8_t* scratch = scratches[worker_idx].get();
    size_t current_desc = kNoFail;
    try {
      while (!abort.load(std::memory_order_relaxed)) {
        if (first_fail_desc.load(std::memory_order_relaxed) != kNoFail) break;
        const size_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
        if (ci >= chunks.size()) break;

        const LoadChunk& c = chunks[ci];
        const VisionTensorLoadDesc& d = descs[c.desc_idx];
        current_desc = c.desc_idx;
        void* read_dst = c.needs_scratch ? static_cast<void*>(scratch) : c.dst;
        if (pread_full(d.fd, read_dst, c.src_bytes, c.file_off) != static_cast<long long>(c.src_bytes)) {
          record_fail(c.desc_idx);
          break;
        }

        if (!c.needs_scratch) {
          current_desc = kNoFail;
          continue;
        }

        if (d.target == VisionTargetFormat::BF16) {
          auto* out = static_cast<uint16_t*>(c.dst);
          if (d.type == GType::Q8_0) {
            convert_q8_0_to_bf16(scratch, out, c.count);
          } else if (d.type == GType::F16) {
            convert_f16_to_bf16(reinterpret_cast<const uint16_t*>(scratch), out, c.count);
          } else {
            convert_f32_to_bf16(reinterpret_cast<const float*>(scratch), out, c.count);
          }
        } else {
          auto* out = static_cast<float*>(c.dst);
          if (d.type == GType::BF16) {
            convert_bf16_to_f32(reinterpret_cast<const uint16_t*>(scratch), out, c.count);
          } else {
            convert_f16_to_f32(reinterpret_cast<const uint16_t*>(scratch), out, c.count);
          }
        }
        current_desc = kNoFail;
      }
    } catch (...) {
      // Defensive: no worker path is expected to throw, but never let an exception escape a
      // std::thread entry point (that would call std::terminate).
      worker_exception.store(true, std::memory_order_relaxed);
      if (current_desc != kNoFail) record_fail(current_desc);
      abort.store(true, std::memory_order_relaxed);
    }
  };

  if (n_threads == 1) {
    worker(0);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    auto join_started = [&]() {
      for (auto& th : threads) {
        if (th.joinable()) th.join();
      }
    };
    try {
      for (size_t t = 0; t < n_threads; ++t) {
        threads.emplace_back(worker, t);
      }
    } catch (const std::exception& e) {
      abort.store(true, std::memory_order_relaxed);
      join_started();
      if (err) *err = std::string("mmproj failed to start worker thread: ") + e.what();
      return false;
    } catch (...) {
      abort.store(true, std::memory_order_relaxed);
      join_started();
      if (err) *err = "mmproj failed to start worker thread";
      return false;
    }
    join_started();
  }

  const size_t failed = first_fail_desc.load(std::memory_order_relaxed);
  if (worker_exception.load(std::memory_order_relaxed)) {
    if (err) {
      *err = (failed != kNoFail) ? "mmproj conversion failed on " + descs[failed].name
                                 : std::string("mmproj vision loader worker failed");
    }
    return false;
  }
  if (failed != kNoFail) {
    if (err) *err = "mmproj read failed on " + descs[failed].name;
    return false;
  }
  return true;
}

}  // namespace ms::ds41
