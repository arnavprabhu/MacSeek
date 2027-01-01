// Portable CPU unit tests for `src/model/vision_load.{hpp,cpp}`:
//   1. Exhaustive 65,536-value F16 -> BF16 LUT bit-exact parity
//   2. Q8_0 -> BF16 edge scales (+0, -0, subnormals, normals, max finite, +/-Inf, qNaN, sNaN) and all int8 quants
//   3. F32 -> BF16, BF16 -> F32, F16 -> F32 conversion parity
//   4. Multi-chunk boundary parity (Q8_0, F16, BF16, F32) across 1-thread and multi-thread runs
//   5. Error propagation: missing tensor, size mismatch, unsupported GType, unaligned Q8_0, and deterministic
//      earliest-tensor failure reporting on truncated GGUF files
//   6. Allocation-failure safety: scratch buffer allocation failure returns an error cleanly (including the
//      nothrow new path) without throwing from worker threads or corrupting destinations
#include "model/vision_load.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "gguf/gguf.hpp"

using namespace ms;
using namespace ms::ds41;

namespace {
// Fault injection for allocation-failure tests: while armed, allocations >= this many bytes throw
// std::bad_alloc (and return nullptr from the std::nothrow overloads).
std::atomic<size_t> g_fail_alloc_min_bytes{std::numeric_limits<size_t>::max()};
}  // namespace

void* operator new(std::size_t n) {
  if (n >= g_fail_alloc_min_bytes.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  if (n >= g_fail_alloc_min_bytes.load(std::memory_order_relaxed)) return nullptr;
  return std::malloc(n ? n : 1);
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
  return ::operator new(n, std::nothrow);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::abort();                                                                      \
    }                                                                                    \
  } while (0)

namespace {

uint16_t ref_f32_to_bf16_bits(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  if ((u & 0x7FFFFFFFu) <= 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
  b.insert(b.end(), p, p + 4);
}

void write_u64(std::vector<uint8_t>& b, uint64_t v) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
  b.insert(b.end(), p, p + 8);
}

void write_str(std::vector<uint8_t>& b, const std::string& s) {
  write_u64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}

struct GgufTensorSpec {
  std::string name;
  std::vector<uint64_t> ne;
  GType gtype;
  std::vector<uint8_t> raw;
};

std::string write_temp_gguf(const std::vector<GgufTensorSpec>& tensors, size_t truncate_tail_bytes = 0) {
  std::vector<uint8_t> gguf;
  gguf.insert(gguf.end(), {'G', 'G', 'U', 'F'});
  write_u32(gguf, 3);
  write_u64(gguf, tensors.size());
  write_u64(gguf, 0);  // 0 metadata KVs

  uint64_t data_off = 0;
  std::vector<uint64_t> offs(tensors.size());
  for (size_t i = 0; i < tensors.size(); ++i) {
    data_off = (data_off + 31) & ~31ull;
    offs[i] = data_off;
    write_str(gguf, tensors[i].name);
    write_u32(gguf, static_cast<uint32_t>(tensors[i].ne.size()));
    for (uint64_t d : tensors[i].ne) write_u64(gguf, d);
    write_u32(gguf, static_cast<uint32_t>(tensors[i].gtype));
    write_u64(gguf, offs[i]);
    data_off += tensors[i].raw.size();
  }
  while (gguf.size() % 32 != 0) gguf.push_back(0);
  const size_t base = gguf.size();
  gguf.resize(base + static_cast<size_t>(data_off), 0);
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (!tensors[i].raw.empty()) {
      std::memcpy(gguf.data() + base + static_cast<size_t>(offs[i]), tensors[i].raw.data(), tensors[i].raw.size());
    }
  }
  if (truncate_tail_bytes > 0 && truncate_tail_bytes < gguf.size()) {
    gguf.resize(gguf.size() - truncate_tail_bytes);
  }

  char tmpl[] = "/tmp/macseek_test_vload_XXXXXX";
  int fd = mkstemp(tmpl);
  CHECK(fd >= 0);
  size_t written = 0;
  while (written < gguf.size()) {
    ssize_t w = write(fd, gguf.data() + written, gguf.size() - written);
    CHECK(w > 0);
    written += static_cast<size_t>(w);
  }
  close(fd);
  return std::string(tmpl);
}

std::string write_temp_raw(const void* data, size_t len) {
  char tmpl[] = "/tmp/macseek_test_vload_raw_XXXXXX";
  int fd = mkstemp(tmpl);
  CHECK(fd >= 0);
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t written = 0;
  while (written < len) {
    ssize_t w = write(fd, p + written, len - written);
    CHECK(w > 0);
    written += static_cast<size_t>(w);
  }
  close(fd);
  return std::string(tmpl);
}

void test_f16_to_bf16_exhaustive() {
  std::vector<uint16_t> src(65536);
  std::vector<uint16_t> dst(65536, 0);
  for (uint32_t h = 0; h < 65536u; ++h) {
    src[h] = static_cast<uint16_t>(h);
  }
  convert_f16_to_bf16(src.data(), dst.data(), src.size());
  for (uint32_t h = 0; h < 65536u; ++h) {
    const uint16_t expected = ref_f32_to_bf16_bits(f16_to_f32(static_cast<uint16_t>(h)));
    CHECK(dst[h] == expected);
  }
  printf("test_vision_load: exhaustive 65,536 F16->BF16 LUT parity OK (0 bit diffs)\n");
}

void test_q8_0_edge_scales() {
  const std::vector<uint16_t> edge_scales = {
      0x0000u,  // +0.0
      0x8000u,  // -0.0
      0x0001u,  // smallest positive subnormal
      0x03FFu,  // largest positive subnormal
      0x8001u,  // smallest negative subnormal
      0x83FFu,  // largest negative subnormal
      0x0400u,  // smallest positive normal
      0x3C00u,  // +1.0
      0xBC00u,  // -1.0
      0x3555u,  // ~0.33325 (non-power-of-two rounding)
      0x7BFFu,  // max finite positive (65504.0)
      0xFBFFu,  // max finite negative (-65504.0)
      0x7C00u,  // +Inf
      0xFC00u,  // -Inf
      0x7E00u,  // +qNaN
      0xFE00u,  // -qNaN
      0x7C01u,  // +sNaN
      0xFC01u,  // -sNaN
      0x7FFFu,  // +qNaN with all payload bits set
      0xFFFFu,  // -qNaN with all payload bits set
  };

  // For each scale, test 8 blocks covering all 256 int8_t values [-128..127].
  const size_t blocks_per_scale = 8;
  const size_t total_blocks = edge_scales.size() * blocks_per_scale;
  std::vector<uint8_t> raw(total_blocks * 34);
  std::vector<uint16_t> got(total_blocks * 32, 0);
  std::vector<uint16_t> ref(total_blocks * 32, 0);

  size_t b = 0;
  for (uint16_t d_bits : edge_scales) {
    const float d = f16_to_f32(d_bits);
    for (size_t g = 0; g < blocks_per_scale; ++g, ++b) {
      uint8_t* blk = raw.data() + b * 34;
      std::memcpy(blk, &d_bits, 2);
      for (int i = 0; i < 32; ++i) {
        const int8_t q = static_cast<int8_t>(-128 + static_cast<int>(g * 32 + i));
        blk[2 + i] = static_cast<uint8_t>(q);
        ref[b * 32 + static_cast<size_t>(i)] = ref_f32_to_bf16_bits(d * static_cast<float>(q));
      }
    }
  }

  convert_q8_0_to_bf16(raw.data(), got.data(), total_blocks);
  for (size_t i = 0; i < ref.size(); ++i) {
    CHECK(got[i] == ref[i]);
  }
  printf("test_vision_load: Q8_0->BF16 edge scales (%zu scales x 256 quants) parity OK (0 bit diffs)\n",
         edge_scales.size());
}

void test_other_conversions() {
  // F32 -> BF16 including ties-to-even, subnormals, +/-0, +/-Inf, qNaN, sNaN.
  const std::vector<uint32_t> f32_bits = {
      0x00000000u, 0x80000000u, 0x00000001u, 0x007FFFFFu, 0x3F800000u, 0x3F808000u,
      0x3F818000u, 0x3F808001u, 0xBF808000u, 0xBF818000u, 0x7F7FFFFFu, 0xFF7FFFFFu,
      0x7F800000u, 0xFF800000u, 0x7FC00000u, 0x7FC12345u, 0x7F800001u, 0xFFC00001u,
  };
  std::vector<float> f32_src(f32_bits.size());
  for (size_t i = 0; i < f32_bits.size(); ++i) std::memcpy(&f32_src[i], &f32_bits[i], 4);
  std::vector<uint16_t> bf_got(f32_src.size(), 0);
  convert_f32_to_bf16(f32_src.data(), bf_got.data(), f32_src.size());
  for (size_t i = 0; i < f32_src.size(); ++i) {
    CHECK(bf_got[i] == ref_f32_to_bf16_bits(f32_src[i]));
  }

  // BF16 -> F32
  std::vector<float> f32_from_bf(bf_got.size(), 0.f);
  convert_bf16_to_f32(bf_got.data(), f32_from_bf.data(), bf_got.size());
  for (size_t i = 0; i < bf_got.size(); ++i) {
    uint32_t u_got = 0;
    std::memcpy(&u_got, &f32_from_bf[i], 4);
    CHECK(u_got == (static_cast<uint32_t>(bf_got[i]) << 16));
  }

  // F16 -> F32
  std::vector<uint16_t> f16_src = {0x0000u, 0x8000u, 0x0001u, 0x3C00u, 0xBC00u, 0x7BFFu, 0x7C00u, 0xFC00u, 0x7E00u};
  std::vector<float> f32_from_f16(f16_src.size(), 0.f);
  convert_f16_to_f32(f16_src.data(), f32_from_f16.data(), f16_src.size());
  for (size_t i = 0; i < f16_src.size(); ++i) {
    float exp = f16_to_f32(f16_src[i]);
    uint32_t a = 0, b = 0;
    std::memcpy(&a, &f32_from_f16[i], 4);
    std::memcpy(&b, &exp, 4);
    CHECK(a == b);
  }
  printf("test_vision_load: F32->BF16, BF16->F32, F16->F32 parity OK\n");
}

void test_multichunk_boundaries() {
  // Exercise chunk boundaries for Q8_0 (65,536 blocks), F16/BF16 (1,048,576 elems), and F32 (524,288 elems).
  const size_t q8_blocks = kVisionLoadChunkQ8Blocks + 17;     // 65,553 blocks -> 2 chunks
  const size_t f16_elems = kVisionLoadChunk16Elems + 19;      // 1,048,595 elems -> 2 chunks
  const size_t bf16_elems = kVisionLoadChunk16Elems + 7;      // 1,048,583 elems -> 2 chunks
  const size_t f32_elems = kVisionLoadChunk32Elems + 23;      // 524,311 elems -> 2 chunks
  const size_t f32_direct_elems = 1024;
  const size_t f16_to_f32_elems = 1024;
  const size_t bf16_to_f32_elems = 1024;

  std::vector<uint8_t> raw;
  auto append_aligned = [&](const void* ptr, size_t nbytes) -> uint64_t {
    while (raw.size() % 32 != 0) raw.push_back(0);
    const uint64_t off = raw.size();
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    raw.insert(raw.end(), p, p + nbytes);
    return off;
  };

  // Q8_0 payload
  std::vector<uint8_t> q8_raw(q8_blocks * 34);
  std::vector<uint16_t> q8_ref(q8_blocks * 32);
  uint64_t seed = 0x123456789ABCDEF0ull;
  auto next_u32 = [&]() -> uint32_t {
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(seed >> 32);
  };
  for (size_t b = 0; b < q8_blocks; ++b) {
    uint16_t d_bits = static_cast<uint16_t>(next_u32() & 0xFFFFu);
    if ((b % 10000) == 0) d_bits = 0x7C00u;  // inject Inf
    if ((b % 10000) == 1) d_bits = 0x7E00u;  // inject qNaN
    std::memcpy(q8_raw.data() + b * 34, &d_bits, 2);
    const float d = f16_to_f32(d_bits);
    for (int i = 0; i < 32; ++i) {
      const int8_t q = static_cast<int8_t>(next_u32() & 0xFFu);
      q8_raw[b * 34 + 2 + static_cast<size_t>(i)] = static_cast<uint8_t>(q);
      q8_ref[b * 32 + static_cast<size_t>(i)] = ref_f32_to_bf16_bits(d * static_cast<float>(q));
    }
  }
  const uint64_t off_q8 = append_aligned(q8_raw.data(), q8_raw.size());

  // F16 -> BF16 payload
  std::vector<uint16_t> f16_raw(f16_elems);
  std::vector<uint16_t> f16_ref(f16_elems);
  for (size_t i = 0; i < f16_elems; ++i) {
    f16_raw[i] = static_cast<uint16_t>((i * 7919u) & 0xFFFFu);
    f16_ref[i] = ref_f32_to_bf16_bits(f16_to_f32(f16_raw[i]));
  }
  const uint64_t off_f16 = append_aligned(f16_raw.data(), f16_raw.size() * 2);

  // BF16 -> BF16 direct payload
  std::vector<uint16_t> bf16_raw(bf16_elems);
  for (size_t i = 0; i < bf16_elems; ++i) {
    bf16_raw[i] = static_cast<uint16_t>((i * 104729u) & 0xFFFFu);
  }
  const uint64_t off_bf16 = append_aligned(bf16_raw.data(), bf16_raw.size() * 2);

  // F32 -> BF16 payload
  std::vector<float> f32_raw(f32_elems);
  std::vector<uint16_t> f32_ref(f32_elems);
  for (size_t i = 0; i < f32_elems; ++i) {
    const uint32_t u = next_u32();
    std::memcpy(&f32_raw[i], &u, 4);
    f32_ref[i] = ref_f32_to_bf16_bits(f32_raw[i]);
  }
  const uint64_t off_f32 = append_aligned(f32_raw.data(), f32_raw.size() * 4);

  // F32 -> F32, F16 -> F32, BF16 -> F32 payloads
  std::vector<float> f32_dir_raw(f32_direct_elems);
  for (size_t i = 0; i < f32_direct_elems; ++i) f32_dir_raw[i] = static_cast<float>(i) * 0.125f - 50.f;
  const uint64_t off_f32_dir = append_aligned(f32_dir_raw.data(), f32_dir_raw.size() * 4);

  std::vector<uint16_t> f16_f32_raw(f16_to_f32_elems);
  std::vector<float> f16_f32_ref(f16_to_f32_elems);
  for (size_t i = 0; i < f16_to_f32_elems; ++i) {
    f16_f32_raw[i] = static_cast<uint16_t>(i * 53u);
    f16_f32_ref[i] = f16_to_f32(f16_f32_raw[i]);
  }
  const uint64_t off_f16_f32 = append_aligned(f16_f32_raw.data(), f16_f32_raw.size() * 2);

  std::vector<uint16_t> bf16_f32_raw(bf16_to_f32_elems);
  std::vector<float> bf16_f32_ref(bf16_to_f32_elems);
  for (size_t i = 0; i < bf16_to_f32_elems; ++i) {
    bf16_f32_raw[i] = static_cast<uint16_t>(0x3F00u + (i & 0xFFu));
    const uint32_t u = static_cast<uint32_t>(bf16_f32_raw[i]) << 16;
    std::memcpy(&bf16_f32_ref[i], &u, 4);
  }
  const uint64_t off_bf16_f32 = append_aligned(bf16_f32_raw.data(), bf16_f32_raw.size() * 2);

  const std::string path = write_temp_raw(raw.data(), raw.size());
  int fd = open(path.c_str(), O_RDONLY);
  CHECK(fd >= 0);

  for (size_t threads : {size_t{1}, size_t{4}, size_t{8}}) {
    std::vector<uint16_t> q8_dst(q8_blocks * 32, 0xAAAAu);
    std::vector<uint16_t> f16_dst(f16_elems, 0xAAAAu);
    std::vector<uint16_t> bf16_dst(bf16_elems, 0xAAAAu);
    std::vector<uint16_t> f32_dst(f32_elems, 0xAAAAu);
    std::vector<float> f32_dir_dst(f32_direct_elems, 0.f);
    std::vector<float> f16_f32_dst(f16_to_f32_elems, 0.f);
    std::vector<float> bf16_f32_dst(bf16_to_f32_elems, 0.f);

    std::vector<VisionTensorLoadDesc> descs = {
        {VisionTargetFormat::BF16, fd, off_q8, q8_blocks * 32, GType::Q8_0, q8_dst.data(), "t.q8"},
        {VisionTargetFormat::BF16, fd, off_f16, f16_elems, GType::F16, f16_dst.data(), "t.f16"},
        {VisionTargetFormat::BF16, fd, off_bf16, bf16_elems, GType::BF16, bf16_dst.data(), "t.bf16"},
        {VisionTargetFormat::BF16, fd, off_f32, f32_elems, GType::F32, f32_dst.data(), "t.f32_bf16"},
        {VisionTargetFormat::F32, fd, off_f32_dir, f32_direct_elems, GType::F32, f32_dir_dst.data(), "t.f32"},
        {VisionTargetFormat::F32, fd, off_f16_f32, f16_to_f32_elems, GType::F16, f16_f32_dst.data(), "t.f16_f32"},
        {VisionTargetFormat::F32, fd, off_bf16_f32, bf16_to_f32_elems, GType::BF16, bf16_f32_dst.data(), "t.bf16_f32"},
    };
    std::string err;
    CHECK(load_vision_tensors_parallel(descs, &err, threads) && err.empty());
    CHECK(std::memcmp(q8_dst.data(), q8_ref.data(), q8_ref.size() * 2) == 0);
    CHECK(std::memcmp(f16_dst.data(), f16_ref.data(), f16_ref.size() * 2) == 0);
    CHECK(std::memcmp(bf16_dst.data(), bf16_raw.data(), bf16_raw.size() * 2) == 0);
    CHECK(std::memcmp(f32_dst.data(), f32_ref.data(), f32_ref.size() * 2) == 0);
    CHECK(std::memcmp(f32_dir_dst.data(), f32_dir_raw.data(), f32_dir_raw.size() * 4) == 0);
    CHECK(std::memcmp(f16_f32_dst.data(), f16_f32_ref.data(), f16_f32_ref.size() * 4) == 0);
    CHECK(std::memcmp(bf16_f32_dst.data(), bf16_f32_ref.data(), bf16_f32_ref.size() * 4) == 0);
  }

  close(fd);
  unlink(path.c_str());
  printf("test_vision_load: multi-chunk boundary parity (1/4/8 threads, all types) OK (0 bit diffs)\n");
}

void test_error_propagation() {
  // Build a GGUF with valid tensors of several types to test descriptor validation.
  std::vector<uint8_t> raw_f32(64 * 4, 0);
  std::vector<uint8_t> raw_q8_ok(2 * 34, 0);   // 64 elements
  std::vector<uint8_t> raw_q4_0(2 * 18, 0);    // unsupported type for vision

  const std::vector<GgufTensorSpec> specs = {
      {"v.ok_f32", {64}, GType::F32, raw_f32},
      {"v.ok_q8", {64}, GType::Q8_0, raw_q8_ok},
      {"v.unsupported_q4", {64}, GType::Q4_0, raw_q4_0},
  };

  const std::string valid_path = write_temp_gguf(specs);
  {
    Gguf g(valid_path);
    VisionTensorLoadDesc desc;
    std::string err;

    // 1. Missing tensor
    CHECK(!prepare_vision_tensor_desc(g, "v.does_not_exist", 64, VisionTargetFormat::F32, nullptr, desc, &err));
    CHECK(err == "mmproj missing tensor: v.does_not_exist");

    // 2. Element count mismatch
    err.clear();
    CHECK(!prepare_vision_tensor_desc(g, "v.ok_f32", 32, VisionTargetFormat::F32, nullptr, desc, &err));
    CHECK(err == "mmproj tensor size mismatch on v.ok_f32");

    // 3. Unsupported GType for BF16 target
    err.clear();
    CHECK(!prepare_vision_tensor_desc(g, "v.unsupported_q4", 64, VisionTargetFormat::BF16, nullptr, desc, &err));
    CHECK(err == "mmproj unsupported tensor type on v.unsupported_q4");

    // 4. Unsupported GType for F32 target (Q8_0 is only supported for BF16 target)
    err.clear();
    CHECK(!prepare_vision_tensor_desc(g, "v.ok_q8", 64, VisionTargetFormat::F32, nullptr, desc, &err));
    CHECK(err == "mmproj unsupported tensor type on v.ok_q8");

    // 5. Unaligned Q8_0 tensor (tested via direct descriptor since Gguf also rejects non-block-aligned rows)
    uint16_t dummy_dst[30] = {};
    VisionTensorLoadDesc unaligned_desc{
        VisionTargetFormat::BF16, -1, 0, 30, GType::Q8_0, dummy_dst, "v.bad_q8_align"};
    err.clear();
    CHECK(!load_vision_tensors_parallel({unaligned_desc}, &err, 1));
    CHECK(err == "mmproj Q8_0 tensor size not block-aligned on v.bad_q8_align");
  }
  unlink(valid_path.c_str());

  // 6. Truncated pread_full failure: multiple truncated tensors in one parallel batch must deterministically
  //    report the earliest failing tensor index.
  std::vector<uint8_t> raw_trunc(4096 * 2 + 1024, 0x3Cu);  // enough for t0_ok (8192 B), short for t1_trunc & t2_trunc
  const std::string trunc_path = write_temp_raw(raw_trunc.data(), raw_trunc.size());
  int tfd = open(trunc_path.c_str(), O_RDONLY);
  CHECK(tfd >= 0);
  {
    std::vector<uint16_t> d0(4096), d1(4096), d2(4096);
    std::vector<VisionTensorLoadDesc> descs = {
        {VisionTargetFormat::BF16, tfd, 0, 4096, GType::F16, d0.data(), "v.t0_ok"},
        {VisionTargetFormat::BF16, tfd, 4096 * 2, 4096, GType::F16, d1.data(), "v.t1_trunc"},
        {VisionTargetFormat::BF16, tfd, 4096 * 4, 4096, GType::F16, d2.data(), "v.t2_trunc"},
    };
    for (size_t threads : {size_t{1}, size_t{4}}) {
      std::string err;
      CHECK(!load_vision_tensors_parallel(descs, &err, threads));
      CHECK(err == "mmproj read failed on v.t1_trunc");
    }
  }
  close(tfd);
  unlink(trunc_path.c_str());

  printf("test_vision_load: error propagation (missing/mismatch/type/align/truncated) OK\n");
}

void test_allocation_failure_safety() {
  // Empty descriptor list is a no-op success.
  {
    std::string err = "unchanged";
    CHECK(load_vision_tensors_parallel({}, &err, 4));
    CHECK(err == "unchanged");

    // Null destination with nonzero elements is rejected before any thread is spawned.
    VisionTensorLoadDesc null_dst{
        VisionTargetFormat::BF16, -1, 0, 1024, GType::F16, nullptr, "v.null_dst"};
    err.clear();
    CHECK(!load_vision_tensors_parallel({null_dst}, &err, 4));
    CHECK(err == "mmproj null destination buffer on v.null_dst");

    // Zero-element descriptor is skipped even with a null destination.
    VisionTensorLoadDesc zero_desc{
        VisionTargetFormat::BF16, -1, 0, 0, GType::F16, nullptr, "v.zero"};
    err.clear();
    CHECK(load_vision_tensors_parallel({zero_desc}, &err, 4));
    CHECK(err.empty());
  }

  // Two F16 -> BF16 tensors of 1024 elements each -> 2 chunks, 2 workers, 2048-byte scratch per worker.
  constexpr size_t kElems = 1024;
  constexpr size_t kBytes = kElems * 2;
  std::vector<uint16_t> raw16(2 * kElems);
  std::vector<uint16_t> ref(2 * kElems);
  for (size_t i = 0; i < raw16.size(); ++i) {
    raw16[i] = static_cast<uint16_t>((i * 7919u) & 0xFFFFu);
    const float f = f16_to_f32(raw16[i]);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) <= 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
    ref[i] = static_cast<uint16_t>(u >> 16);
  }
  const std::string path = write_temp_raw(raw16.data(), raw16.size() * 2);
  int fd = open(path.c_str(), O_RDONLY);
  CHECK(fd >= 0);

  for (size_t threads : {size_t{1}, size_t{4}}) {
    std::vector<uint16_t> dst0(kElems, 0xAAAAu);
    std::vector<uint16_t> dst1(kElems, 0xAAAAu);
    std::vector<VisionTensorLoadDesc> descs = {
        {VisionTargetFormat::BF16, fd, 0, kElems, GType::F16, dst0.data(), "v.alloc0"},
        {VisionTargetFormat::BF16, fd, kBytes, kElems, GType::F16, dst1.data(), "v.alloc1"},
    };

    // Arm allocation failure for the per-worker scratch buffers (>= kBytes) right before the call.
    g_fail_alloc_min_bytes.store(kBytes, std::memory_order_relaxed);
    std::string err;
    const bool ok = load_vision_tensors_parallel(descs, &err, threads);
    g_fail_alloc_min_bytes.store(std::numeric_limits<size_t>::max(), std::memory_order_relaxed);
    CHECK(!ok);
    CHECK(err == "mmproj worker scratch allocation failed");
    // Failure happens before workers read or write any chunk.
    for (uint16_t v : dst0) CHECK(v == 0xAAAAu);
    for (uint16_t v : dst1) CHECK(v == 0xAAAAu);

    // Without fault injection the same batch succeeds and matches the reference conversion.
    err.clear();
    CHECK(load_vision_tensors_parallel(descs, &err, threads) && err.empty());
    CHECK(std::memcmp(dst0.data(), ref.data(), kBytes) == 0);
    CHECK(std::memcmp(dst1.data(), ref.data() + kElems, kBytes) == 0);
  }

  close(fd);
  unlink(path.c_str());
  printf("test_vision_load: allocation-failure safety (1/4 threads, null/empty desc) OK\n");
}

}  // namespace

int main() {
  test_f16_to_bf16_exhaustive();
  test_q8_0_edge_scales();
  test_other_conversions();
  test_multichunk_boundaries();
  test_error_propagation();
  test_allocation_failure_safety();
  printf("test_vision_load: ALL PASSED\n");
  return 0;
}
