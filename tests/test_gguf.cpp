// GGUF parser test: all 5 splits of the real model vs docs/tensors.txt (all 1043 tensors: name, type, dims, nbytes,
// file, absolute offset) + typed metadata spot checks. Skips (exit 0) if the model files are absent.
#include "gguf/gguf.hpp"
#include "core/timer.hpp"
#include "model/engram_hash.hpp"
#include "store/engram.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static std::string repo_root() { std::string f = __FILE__; return f.substr(0, f.rfind("/tests/")); }

static std::string dims_str(const ms::TensorInfo& t) {
  std::string s = "[";
  for (int d = 0; d < t.n_dims; d++) { if (d) s += ", "; s += std::to_string(t.ne[d]); }
  return s + "]";
}

namespace {
struct TempFile {
  std::string path;
  explicit TempFile(std::string p) : path(std::move(p)) {}
  static TempFile named(const std::string& name) {
    const char* tmp = getenv("TMPDIR");
    return TempFile(std::string(tmp ? tmp : "/tmp") + "/ms_test_gguf_" + std::to_string((long long)getpid()) + "_" + name);
  }
  ~TempFile() { if (!path.empty()) unlink(path.c_str()); }
};

struct Buf {
  std::vector<uint8_t> b;
  void raw(const void* p, size_t n) { const auto* s = (const uint8_t*)p; b.insert(b.end(), s, s + n); }
  void u8(uint8_t v) { b.push_back(v); }
  void u32(uint32_t v) { raw(&v, 4); }
  void u64(uint64_t v) { raw(&v, 8); }
  void str(const std::string& s) { u64(s.size()); raw(s.data(), s.size()); }
  void header(uint64_t nt, uint64_t nkv, uint32_t ver = 3) { raw("GGUF", 4); u32(ver); u64(nt); u64(nkv); }
  bool write(const std::string& path) const {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    if (!b.empty()) out.write((const char*)b.data(), (std::streamsize)b.size());
    return out.good();
  }
};

struct GgufBuf {
  std::vector<uint8_t> b;
  void raw(const void* p, size_t n) { const auto* u = (const uint8_t*)p; b.insert(b.end(), u, u + n); }
  template <class T> void put(T v) { raw(&v, sizeof v); }
  void str(const std::string& s) { put<uint64_t>(s.size()); raw(s.data(), s.size()); }
  void header(uint32_t ver, uint64_t nt, uint64_t nkv) { raw("GGUF", 4); put<uint32_t>(ver); put<uint64_t>(nt); put<uint64_t>(nkv); }
  void kv_key(const std::string& k, ms::KvType t) { str(k); put<uint32_t>((uint32_t)t); }
  bool write(const std::string& path) const {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.good()) return false;
    if (!b.empty()) out.write((const char*)b.data(), (std::streamsize)b.size());
    return out.good();
  }
};

template <class Fn>
void check_throws(Fn&& fn, const char* what) {
  bool threw = false;
  try {
    fn();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw, "expected std::runtime_error: %s", what);
}

void test_malformed_and_bounds() {
  // type_bytes divisibility and overflow
  check_throws([] { (void)ms::type_bytes(ms::GType::IQ1_S, 100); }, "type_bytes non-divisible");
  check_throws([] { (void)ms::type_bytes(ms::GType::F32, std::numeric_limits<uint64_t>::max() - 3); }, "type_bytes F32 overflow");
  check_throws([] {
    uint64_t blocks = std::numeric_limits<uint64_t>::max() / 292 + 1;
    (void)ms::type_bytes(ms::GType::Q8_K, blocks * 256);
  }, "type_bytes Q8_K overflow");

  // TensorInfo::nelements() validation and overflow
  check_throws([] { ms::TensorInfo ti; ti.ne[0] = 0; (void)ti.nelements(); }, "nelements zero dim");
  check_throws([] { ms::TensorInfo ti; ti.ne[0] = -4; (void)ti.nelements(); }, "nelements negative dim");
  check_throws([] { ms::TensorInfo ti; ti.ne[0] = 1LL << 32; ti.ne[1] = 1LL << 32; (void)ti.nelements(); }, "nelements overflow");

  // Missing file and empty file
  check_throws([] { ms::Gguf g(std::vector<std::string>{"/tmp/ms_nonexistent_file_999999.gguf"}); }, "missing file");
  {
    auto tf = TempFile::named("empty.gguf");
    Buf b; CHECK(b.write(tf.path), "write empty");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "empty file");
  }

  // Truncated scalar KV
  {
    auto tf = TempFile::named("trunc_scalar.gguf");
    Buf b; b.header(0, 1); b.str("k"); b.u32((uint32_t)ms::KvType::U64); b.u32(123);  // only 4 of 8 bytes
    CHECK(b.write(tf.path), "write trunc_scalar");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "truncated scalar");
  }

  // String length > remaining file size
  {
    auto tf = TempFile::named("huge_str.gguf");
    Buf b; b.header(0, 1); b.u64(1ull << 28);
    CHECK(b.write(tf.path), "write huge_str");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "string past EOF");
  }

  // Huge array counts > remaining file size
  {
    auto tf = TempFile::named("huge_arr_u32.gguf");
    Buf b; b.header(0, 1); b.str("a"); b.u32((uint32_t)ms::KvType::ARR);
    b.u32((uint32_t)ms::KvType::U32); b.u64(1ull << 30);
    CHECK(b.write(tf.path), "write huge_arr_u32");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "huge u32 array");
  }
  {
    auto tf = TempFile::named("huge_arr_str.gguf");
    Buf b; b.header(0, 1); b.str("a"); b.u32((uint32_t)ms::KvType::ARR);
    b.u32((uint32_t)ms::KvType::STR); b.u64(1ull << 28);
    CHECK(b.write(tf.path), "write huge_arr_str");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "huge str array");
  }

  // Deeply nested arrays (> 16 levels) rejected; shallow nested arrays accepted
  {
    auto tf = TempFile::named("deep_arr.gguf");
    Buf b; b.header(0, 1); b.str("nested"); b.u32((uint32_t)ms::KvType::ARR);
    for (int d = 0; d < 17; d++) { b.u32((uint32_t)ms::KvType::ARR); b.u64(1); }
    b.u32((uint32_t)ms::KvType::U32); b.u64(1); b.u32(7);
    CHECK(b.write(tf.path), "write deep_arr");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "deeply nested array");
  }
  {
    auto tf = TempFile::named("valid_nested.gguf");
    Buf b; b.header(0, 2);
    b.str("general.alignment"); b.u32((uint32_t)ms::KvType::U32); b.u32(64);
    b.str("nested"); b.u32((uint32_t)ms::KvType::ARR);
    b.u32((uint32_t)ms::KvType::ARR); b.u64(1);
    b.u32((uint32_t)ms::KvType::U32); b.u64(2); b.u32(11); b.u32(22);
    CHECK(b.write(tf.path), "write valid_nested");
    ms::Gguf g(std::vector<std::string>{tf.path});
    CHECK(g.alignment() == 64, "valid alignment 64");
    const auto* v = g.kv("nested");
    CHECK(v && v->type == ms::KvType::ARR && v->aa.size() == 1 && v->aa[0].ai.size() == 2 && v->aa[0].ai[1] == 22, "valid nested arr");
    check_throws([&] { (void)g.at("does_not_exist"); }, "Gguf::at missing tensor");
  }

  // Zero and non-power-of-two general.alignment
  for (uint32_t bad_align : {0u, 3u, 48u}) {
    auto tf = TempFile::named("align_" + std::to_string(bad_align) + ".gguf");
    Buf b; b.header(0, 1); b.str("general.alignment"); b.u32((uint32_t)ms::KvType::U32); b.u32(bad_align);
    CHECK(b.write(tf.path), "write bad align");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "bad alignment");
  }

  // Tensor dimension overflow, zero dim, block-size mismatch, offset wraparound, and past EOF
  {
    auto tf = TempFile::named("dim_ovf.gguf");
    Buf b; b.header(1, 0);
    b.str("t"); b.u32(2); b.u64(1ull << 40); b.u64(1ull << 30); b.u32((uint32_t)ms::GType::F32); b.u64(0);
    while (b.b.size() % 32 != 0) b.u8(0);
    CHECK(b.write(tf.path), "write dim_ovf");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "tensor dim overflow");
  }
  {
    auto tf = TempFile::named("dim_zero.gguf");
    Buf b; b.header(1, 0);
    b.str("t"); b.u32(1); b.u64(0); b.u32((uint32_t)ms::GType::F32); b.u64(0);
    CHECK(b.write(tf.path), "write dim_zero");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "tensor zero dim");
  }
  {
    auto tf = TempFile::named("bad_blck.gguf");
    Buf b; b.header(1, 0);
    b.str("t"); b.u32(1); b.u64(100); b.u32((uint32_t)ms::GType::IQ1_S); b.u64(0);
    b.b.resize(b.b.size() + 256, 0);
    CHECK(b.write(tf.path), "write bad_blck");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "tensor row not multiple of block size");
  }
  {
    auto tf = TempFile::named("off_wrap.gguf");
    Buf b; b.header(1, 0);
    b.str("t"); b.u32(1); b.u64(4); b.u32((uint32_t)ms::GType::F32); b.u64(std::numeric_limits<uint64_t>::max() - 16);
    while (b.b.size() % 32 != 0) b.u8(0);
    b.b.resize(b.b.size() + 64, 0);
    CHECK(b.write(tf.path), "write off_wrap");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "tensor offset wraparound");
  }
  {
    auto tf = TempFile::named("past_eof.gguf");
    Buf b; b.header(1, 0);
    b.str("t"); b.u32(1); b.u64(256); b.u32((uint32_t)ms::GType::F32); b.u64(0);
    while (b.b.size() % 32 != 0) b.u8(0);
    b.b.resize(b.b.size() + 64, 0);  // needs 1024 bytes
    CHECK(b.write(tf.path), "write past_eof");
    check_throws([&] { ms::Gguf g(std::vector<std::string>{tf.path}); }, "tensor data past EOF");
  }

  // Multi-split constructor failure closes earlier split fds
  {
    auto s0 = TempFile::named("split0.gguf"), s1 = TempFile::named("split1.gguf");
    Buf b0; b0.header(0, 0); CHECK(b0.write(s0.path), "write split0");
    Buf b1; b1.raw("NOPE", 4); CHECK(b1.write(s1.path), "write split1");
    int probe_before = open("/dev/null", O_RDONLY);
    close(probe_before);
    check_throws([&] { ms::Gguf g(std::vector<std::string>{s0.path, s1.path}); }, "second split failure");
    int probe_after = open("/dev/null", O_RDONLY);
    close(probe_after);
    CHECK(probe_before == probe_after, "fd leak on split constructor failure (%d vs %d)", probe_before, probe_after);
  }

  // expand_splits() rejects invalid split totals (00000 and > 1024)
  check_throws([] { (void)ms::Gguf::expand_splits("/a/b-00001-of-00000.gguf"); }, "expand_splits 00000");
  check_throws([] { (void)ms::Gguf::expand_splits("/a/b-00001-of-01025.gguf"); }, "expand_splits 01025");
  CHECK(ms::Gguf::expand_splits("/a/b-00001-of-01024.gguf").size() == 1024, "expand_splits 1024");

  // EngramHashParams::init() bounds and EngramHasher out-of-range token handling
  {
    std::vector<int64_t> tm(16), lm(8, 3), hv(48, 7), ho(48);
    for (int i = 0; i < 16; i++) tm[(size_t)i] = i;
    for (int i = 0; i < 48; i++) ho[(size_t)i] = (int64_t)i * 7;

    ms::EngramHashParams p;
    CHECK(p.init(tm, 2, lm, hv, ho, /*n_rows=*/336, /*vocab_size=*/16), "engram valid params");

    {
      auto bad_hv = hv;
      bad_hv[5] = 0;
      ms::EngramHashParams bp;
      CHECK(!bp.init(tm, 2, lm, bad_hv, ho), "engram rejects zero prime");
    }
    {
      auto bad_hv = hv;
      bad_hv[5] = -3;
      ms::EngramHashParams bp;
      CHECK(!bp.init(tm, 2, lm, bad_hv, ho), "engram rejects negative prime");
    }
    {
      auto bad_ho = ho;
      bad_ho[5] = -1;
      ms::EngramHashParams bp;
      CHECK(!bp.init(tm, 2, lm, hv, bad_ho), "engram rejects negative offset");
    }
    {
      auto bad_ho = ho;
      bad_ho[5] = std::numeric_limits<int64_t>::max();
      ms::EngramHashParams bp;
      CHECK(!bp.init(tm, 2, lm, hv, bad_ho), "engram rejects offset+prime overflow");
    }
    {
      ms::EngramHashParams bp;
      CHECK(!bp.init(tm, 2, lm, hv, ho, /*n_rows=*/335, /*vocab_size=*/16), "engram rejects ho+hv > n_rows");
    }
    {
      ms::EngramHashParams bp;
      CHECK(!bp.init(tm, 2, lm, hv, ho, /*n_rows=*/336, /*vocab_size=*/17), "engram rejects short token_map");
    }

    // Out-of-range tokens in set_history() and hash_from() are treated as kDead
    ms::EngramHasher h_oor(&p), h_mask(&p);
    int32_t hist_oor[3] = {-5, 3, 999};
    h_oor.set_history(hist_oor, 3, 3);
    CHECK(h_oor.state().hist[0] == ms::EngramHasher::kDead &&
          h_oor.state().hist[1] == 3 &&
          h_oor.state().hist[2] == ms::EngramHasher::kDead, "engram set_history bounds");

    int32_t toks_oor[4] = {1, -1, 16, std::numeric_limits<int32_t>::max()};
    int32_t toks_ref[4] = {1, 0, 0, 0};
    bool mask_ref[4] = {true, false, false, false};
    uint32_t out_oor[4 * 48] = {}, out_ref[4 * 48] = {};
    auto st_oor = h_oor.hash_from(ms::EngramHasher::State{}, toks_oor, 4, out_oor, nullptr);
    auto st_ref = h_mask.hash_from(ms::EngramHasher::State{}, toks_ref, 4, out_ref, mask_ref);
    CHECK(st_oor == st_ref && memcmp(out_oor, out_ref, sizeof out_oor) == 0, "engram hash_from out-of-range == kDead");
  }

  // EngramFetcher rejects row_bytes whose worst-case single-row aligned read exceeds IoPool scratch
  {
    int fd = open("/dev/null", O_RDONLY);
    CHECK(fd >= 0, "open /dev/null");
    if (fd >= 0) {
      ms::EngramOptions exact_o;
      exact_o.threads = 1;
      exact_o.cache_bytes = 0;
      exact_o.mode = ms::EngramReadMode::Exact;
      exact_o.max_merge = 64u << 10;  // scratch = 81920 B
      {
        ms::EngramFetcher ok_f(fd, 0, 81920, 1, exact_o);
        CHECK(ok_f.row_bytes() == 81920, "engram exact max scratch fit");
      }
      check_throws([&] { ms::EngramFetcher f(fd, 0, 81921, 1, exact_o); }, "engram exact oversized row_bytes");

      ms::EngramOptions p16_o = exact_o;
      p16_o.mode = ms::EngramReadMode::Page16K;
      {
        ms::EngramFetcher ok_f(fd, 0, 65536, 1, p16_o);
        CHECK(ok_f.row_bytes() == 65536, "engram 16k max scratch fit");
      }
      check_throws([&] { ms::EngramFetcher f(fd, 0, 65538, 1, p16_o); }, "engram 16k oversized row_bytes");
      close(fd);
    }
  }
}

void test_read_gguf_metadata() {
  const std::string base = "/tmp/macseek_test_gguf_meta_" + std::to_string(getpid());

  // 1) Valid GGUF v3 with scalars, strings, flat arrays, nested array, and non-zero tensor count (no tensor data)
  {
    TempFile tf(base + "_valid.gguf");
    GgufBuf g;
    g.header(3, /*nt=*/5, /*nkv=*/7);

    // unrequested scalar (I32)
    g.kv_key("skip.i32", ms::KvType::I32);
    g.put<int32_t>(-42);

    // unrequested string
    g.kv_key("skip.str", ms::KvType::STR);
    g.str("skip-me-payload");

    // unrequested nested array: ARR of ARR of STR + ARR of I32
    g.kv_key("skip.nested", ms::KvType::ARR);
    g.put<uint32_t>((uint32_t)ms::KvType::ARR);
    g.put<uint64_t>(2);
    // inner 0: ARR of STR ["a", "bb"]
    g.put<uint32_t>((uint32_t)ms::KvType::STR);
    g.put<uint64_t>(2);
    g.str("a");
    g.str("bb");
    // inner 1: ARR of STR ["ccc"]
    g.put<uint32_t>((uint32_t)ms::KvType::STR);
    g.put<uint64_t>(1);
    g.str("ccc");

    // requested string
    g.kv_key("want.str", ms::KvType::STR);
    g.str("gpt2");

    // requested bool
    g.kv_key("want.bool", ms::KvType::BOOL);
    g.put<uint8_t>(1);

    // requested string array
    g.kv_key("want.tokens", ms::KvType::ARR);
    g.put<uint32_t>((uint32_t)ms::KvType::STR);
    g.put<uint64_t>(3);
    g.str("t0");
    g.str("t1");
    g.str("t2");

    // requested int array
    g.kv_key("want.ints", ms::KvType::ARR);
    g.put<uint32_t>((uint32_t)ms::KvType::I64);
    g.put<uint64_t>(3);
    g.put<int64_t>(10);
    g.put<int64_t>(-20);
    g.put<int64_t>(3000000000LL);

    CHECK(g.write(tf.path), "write valid synthetic gguf");

    // Filtered read: must skip unrequested keys (including nested array) and stop before tensor table
    std::unordered_set<std::string> filter = {"want.str", "want.bool", "want.tokens", "want.ints", "absent.key"};
    std::unordered_map<std::string, ms::KvValue> kv;
    std::string err;
    CHECK(ms::read_gguf_metadata(tf.path, &filter, kv, &err), "filtered read failed: %s", err.c_str());
    CHECK(kv.size() == 4, "filtered kv count %zu", kv.size());
    CHECK(!kv.count("skip.i32") && !kv.count("skip.str") && !kv.count("skip.nested"), "skipped keys leaked");
    CHECK(kv["want.str"].type == ms::KvType::STR && kv["want.str"].s == "gpt2", "want.str");
    CHECK(kv["want.bool"].type == ms::KvType::BOOL && kv["want.bool"].i == 1, "want.bool");
    CHECK(kv["want.tokens"].type == ms::KvType::ARR && kv["want.tokens"].as.size() == 3 &&
          kv["want.tokens"].as[2] == "t2", "want.tokens");
    CHECK(kv["want.ints"].type == ms::KvType::ARR && kv["want.ints"].ai.size() == 3 &&
          kv["want.ints"].ai[1] == -20 && kv["want.ints"].ai[2] == 3000000000LL, "want.ints");

    // Unfiltered read: decodes all 7 keys including the nested array
    std::unordered_map<std::string, ms::KvValue> all;
    CHECK(ms::read_gguf_metadata(tf.path, nullptr, all, &err), "unfiltered read failed: %s", err.c_str());
    CHECK(all.size() == 7, "unfiltered kv count %zu", all.size());
    CHECK(all["skip.nested"].type == ms::KvType::ARR && all["skip.nested"].arr_type == ms::KvType::ARR &&
          all["skip.nested"].aa.size() == 2 && all["skip.nested"].aa[0].as.size() == 2 &&
          all["skip.nested"].aa[1].as[0] == "ccc", "nested array decode");
  }

  // 2) Missing file -> false + non-empty err, no abort
  {
    std::unordered_map<std::string, ms::KvValue> kv;
    std::string err;
    CHECK(!ms::read_gguf_metadata(base + "_does_not_exist.gguf", nullptr, kv, &err), "missing file should fail");
    CHECK(!err.empty(), "missing file should set err");
  }

  // 3) Bad magic -> false + non-empty err, no abort
  {
    TempFile tf(base + "_bad_magic.gguf");
    GgufBuf g;
    g.raw("NOPE", 4);
    g.put<uint32_t>(3);
    g.put<uint64_t>(0);
    g.put<uint64_t>(0);
    CHECK(g.write(tf.path), "write bad magic");
    std::unordered_map<std::string, ms::KvValue> kv;
    std::string err;
    CHECK(!ms::read_gguf_metadata(tf.path, nullptr, kv, &err), "bad magic should fail");
    CHECK(!err.empty(), "bad magic should set err");
  }

  // 4) Unsupported version (< 2) -> false + non-empty err, no abort
  {
    TempFile tf(base + "_bad_ver.gguf");
    GgufBuf g;
    g.header(1, 0, 0);
    CHECK(g.write(tf.path), "write bad version");
    std::unordered_map<std::string, ms::KvValue> kv;
    std::string err;
    CHECK(!ms::read_gguf_metadata(tf.path, nullptr, kv, &err), "v1 should fail");
    CHECK(!err.empty(), "v1 should set err");
  }

  // 5) Truncated header -> false + non-empty err, no abort
  {
    TempFile tf(base + "_trunc_hdr.gguf");
    GgufBuf g;
    g.raw("GGUF", 4);
    g.put<uint32_t>(3);
    CHECK(g.write(tf.path), "write truncated header");
    std::unordered_map<std::string, ms::KvValue> kv;
    std::string err;
    CHECK(!ms::read_gguf_metadata(tf.path, nullptr, kv, &err), "truncated header should fail");
    CHECK(!err.empty(), "truncated header should set err");
  }

  // 6) Truncated KV array -> false + non-empty err, no abort
  {
    TempFile tf(base + "_trunc_kv.gguf");
    GgufBuf g;
    g.header(3, 0, 1);
    g.kv_key("big.arr", ms::KvType::ARR);
    g.put<uint32_t>((uint32_t)ms::KvType::U32);
    g.put<uint64_t>(1000);  // claims 4000 bytes, none follow
    CHECK(g.write(tf.path), "write truncated kv");
    std::unordered_map<std::string, ms::KvValue> kv;
    std::string err;
    CHECK(!ms::read_gguf_metadata(tf.path, nullptr, kv, &err), "truncated array should fail");
    CHECK(!err.empty(), "truncated array should set err");
  }

  // 7) Unknown KV type -> false + non-empty err, no abort
  {
    TempFile tf(base + "_bad_type.gguf");
    GgufBuf g;
    g.header(3, 0, 1);
    g.str("bad.key");
    g.put<uint32_t>(99);
    CHECK(g.write(tf.path), "write bad kv type");
    std::unordered_map<std::string, ms::KvValue> kv;
    std::string err;
    CHECK(!ms::read_gguf_metadata(tf.path, nullptr, kv, &err), "unknown kv type should fail");
    CHECK(!err.empty(), "unknown kv type should set err");
  }

  // 8) Empty file -> false + non-empty err
  {
    TempFile tf(base + "_empty.gguf");
    GgufBuf g;
    CHECK(g.write(tf.path), "write empty");
    std::unordered_map<std::string, ms::KvValue> kv;
    std::string err;
    CHECK(!ms::read_gguf_metadata(tf.path, nullptr, kv, &err), "empty file should fail");
    CHECK(!err.empty(), "empty file should set err");
  }

  // 9) Deeply nested arrays (> 16 levels) -> rejected both when skipped (filtered) and decoded (unfiltered)
  {
    TempFile tf(base + "_deep_arr.gguf");
    GgufBuf g;
    g.header(3, 0, 1);
    g.kv_key("deep.arr", ms::KvType::ARR);
    for (int d = 0; d < 17; d++) {
      g.put<uint32_t>((uint32_t)ms::KvType::ARR);
      g.put<uint64_t>(1);
    }
    g.put<uint32_t>((uint32_t)ms::KvType::U32);
    g.put<uint64_t>(1);
    g.put<uint32_t>(7);
    CHECK(g.write(tf.path), "write deep_arr");
    std::unordered_set<std::string> filter = {"other.key"};
    std::unordered_map<std::string, ms::KvValue> kv;
    std::string err;
    CHECK(!ms::read_gguf_metadata(tf.path, &filter, kv, &err), "deep nested skip should fail");
    CHECK(!err.empty(), "deep nested skip should set err");
    err.clear();
    CHECK(!ms::read_gguf_metadata(tf.path, nullptr, kv, &err), "deep nested read should fail");
    CHECK(!err.empty(), "deep nested read should set err");
  }

  // 10) Huge array count (overflow/OOM guard) -> rejected cleanly
  {
    TempFile tf(base + "_huge_arr.gguf");
    GgufBuf g;
    g.header(3, 0, 1);
    g.kv_key("huge.arr", ms::KvType::ARR);
    g.put<uint32_t>((uint32_t)ms::KvType::U32);
    g.put<uint64_t>((1ull << 62) + 1);
    g.put<uint32_t>(0);
    CHECK(g.write(tf.path), "write huge_arr");
    std::unordered_set<std::string> filter = {"other.key"};
    std::unordered_map<std::string, ms::KvValue> kv;
    std::string err;
    CHECK(!ms::read_gguf_metadata(tf.path, &filter, kv, &err), "huge arr skip should fail");
    CHECK(!err.empty(), "huge arr skip should set err");
    err.clear();
    CHECK(!ms::read_gguf_metadata(tf.path, nullptr, kv, &err), "huge arr read should fail");
    CHECK(!err.empty(), "huge arr read should set err");
  }
}

void test_float_to_i64_bounds() {
  auto tf = TempFile::named("float_i64_bounds.gguf");
  GgufBuf g;
  const double d_nan = std::numeric_limits<double>::quiet_NaN();
  const double d_pinf = std::numeric_limits<double>::infinity();
  const double d_ninf = -std::numeric_limits<double>::infinity();
  const double d_2p63 = 9223372036854775808.0;   // 0x1p63 == (double)INT64_MAX (out of range!)
  const double d_n2p63 = -9223372036854775808.0; // -0x1p63 == INT64_MIN (in range!)
  const float f_nan = std::numeric_limits<float>::quiet_NaN();
  const float f_2p63 = 9223372036854775808.0f;

  g.header(3, /*nt=*/0, /*nkv=*/15);
  // Scalar F64 / F32 values
  g.kv_key("f64.ok_pos", ms::KvType::F64); g.put<double>(42.75);
  g.kv_key("f64.ok_min", ms::KvType::F64); g.put<double>(d_n2p63);
  g.kv_key("f64.nan", ms::KvType::F64); g.put<double>(d_nan);
  g.kv_key("f64.pinf", ms::KvType::F64); g.put<double>(d_pinf);
  g.kv_key("f64.ninf", ms::KvType::F64); g.put<double>(d_ninf);
  g.kv_key("f64.2p63", ms::KvType::F64); g.put<double>(d_2p63);
  g.kv_key("f64.big_pos", ms::KvType::F64); g.put<double>(1e20);
  g.kv_key("f64.big_neg", ms::KvType::F64); g.put<double>(-1e20);
  g.kv_key("f32.nan", ms::KvType::F32); g.put<float>(f_nan);
  g.kv_key("f32.2p63", ms::KvType::F32); g.put<float>(f_2p63);

  // Array F64 values
  auto put_f64_arr = [&](const std::string& key, const std::vector<double>& vals) {
    g.kv_key(key, ms::KvType::ARR);
    g.put<uint32_t>((uint32_t)ms::KvType::F64);
    g.put<uint64_t>(vals.size());
    for (double v : vals) g.put<double>(v);
  };
  put_f64_arr("arr.ok", {d_n2p63, -7.0, 0.0, 123.5});
  put_f64_arr("arr.nan", {1.0, d_nan, 2.0});
  put_f64_arr("arr.pinf", {1.0, d_pinf});
  put_f64_arr("arr.2p63", {1.0, d_2p63});
  put_f64_arr("arr.oob_neg", {1.0, -1e20});

  CHECK(g.write(tf.path), "write float_i64_bounds");
  ms::Gguf gguf(std::vector<std::string>{tf.path});

  constexpr int64_t kDef = -999;
  CHECK(gguf.get_i64("f64.ok_pos", kDef) == 42, "f64.ok_pos");
  CHECK(gguf.get_i64("f64.ok_min", kDef) == std::numeric_limits<int64_t>::min(), "f64.ok_min");
  CHECK(gguf.get_i64("f64.nan", kDef) == kDef, "f64.nan returns default");
  CHECK(gguf.get_i64("f64.pinf", kDef) == kDef, "f64.pinf returns default");
  CHECK(gguf.get_i64("f64.ninf", kDef) == kDef, "f64.ninf returns default");
  CHECK(gguf.get_i64("f64.2p63", kDef) == kDef, "f64.2p63 returns default");
  CHECK(gguf.get_i64("f64.big_pos", kDef) == kDef, "f64.big_pos returns default");
  CHECK(gguf.get_i64("f64.big_neg", kDef) == kDef, "f64.big_neg returns default");
  CHECK(gguf.get_i64("f32.nan", kDef) == kDef, "f32.nan returns default");
  CHECK(gguf.get_i64("f32.2p63", kDef) == kDef, "f32.2p63 returns default");

  auto ok_arr = gguf.get_arr_i64("arr.ok");
  CHECK(ok_arr.size() == 4 && ok_arr[0] == std::numeric_limits<int64_t>::min() && ok_arr[1] == -7 &&
        ok_arr[2] == 0 && ok_arr[3] == 123, "arr.ok");
  CHECK(gguf.get_arr_i64("arr.nan").empty(), "arr.nan returns empty");
  CHECK(gguf.get_arr_i64("arr.pinf").empty(), "arr.pinf returns empty");
  CHECK(gguf.get_arr_i64("arr.2p63").empty(), "arr.2p63 returns empty");
  CHECK(gguf.get_arr_i64("arr.oob_neg").empty(), "arr.oob_neg returns empty");
}
}  // namespace

int main() {
  // type table sanity
  CHECK(ms::type_bytes(ms::GType::IQ1_S, 256) == 50, "IQ1_S size");
  CHECK(ms::type_bytes(ms::GType::IQ2_XXS, 256) == 66, "IQ2_XXS size");
  CHECK(ms::type_bytes(ms::GType::IQ4_NL, 256) == 144, "IQ4_NL size");
  CHECK(ms::type_bytes(ms::GType::Q6_K, 5120) == 4200, "Q6_K size");
  CHECK(ms::Gguf::expand_splits("/a/b-00002-of-00005.gguf").size() == 5, "expand");
  CHECK(ms::Gguf::expand_splits("/a/b.gguf").size() == 1, "expand single");

  test_malformed_and_bounds();
  test_read_gguf_metadata();
  test_float_to_i64_bounds();

  std::string path = ms::Gguf::default_model_path();
  if (!ms::Gguf::exists(path)) {
    printf("test_gguf: model not found (%s), SKIP real-model checks; synthetic checks %s\n", path.c_str(),
           fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
  }
  ms::Timer t;
  ms::Gguf g(path);
  double ms_parse = t.ms();
  CHECK(g.n_splits() >= 1 && g.n_splits() == g.get_i64("split.count", g.n_splits()), "splits %d", g.n_splits());
  CHECK(g.tensors().size() == 1043, "tensors %zu", g.tensors().size());
  CHECK(g.alignment() == 32, "align");

  // tensor table vs docs/tensors.txt (exact types/offsets for 1017 UD-IQ1_S; exact names & shapes for all DS4.1 builds)
  const bool is_1017_ud = path.find("1017") != std::string::npos && path.find("UD-IQ1_S") != std::string::npos;
  std::ifstream in(repo_root() + "/docs/tensors.txt");
  CHECK(in.good(), "docs/tensors.txt missing");
  std::string line; size_t n = 0, ok = 0;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::vector<std::string> col; std::stringstream ss(line); std::string c;
    while (std::getline(ss, c, '\t')) col.push_back(c);
    CHECK(col.size() == 6, "bad line %s", line.c_str());
    if (col.size() != 6) continue;
    n++;
    const ms::TensorInfo* ti = g.find(col[0]);
    CHECK(ti, "missing tensor %s", col[0].c_str());
    if (!ti) continue;
    bool good = true;
    good &= dims_str(*ti) == col[2];
    good &= ti->nbytes == ms::type_bytes(ti->type, (uint64_t)ti->nelements());
    if (is_1017_ud) {
      good &= std::string(ms::type_name(ti->type)) == col[1];
      good &= std::to_string(ti->nbytes) == col[3];
      good &= g.basename(ti->split) == col[4];
      good &= std::to_string(ti->offset) == col[5];
    }
    CHECK(good, "mismatch %s: got %s %s %llu %s %llu", col[0].c_str(), ms::type_name(ti->type), dims_str(*ti).c_str(),
          (unsigned long long)ti->nbytes, g.basename(ti->split).c_str(), (unsigned long long)ti->offset);
    ok += good;
  }
  CHECK(n == 1043, "docs lines %zu", n);

  // metadata: typed scalars and arrays
  CHECK(g.get_str("general.architecture") == "deepseek41", "arch");
  CHECK(g.get_i64("deepseek41.block_count") == 40, "block_count");
  CHECK(g.get_i64("deepseek41.expert_count") == 384, "experts");
  CHECK(g.kv("deepseek41.expert_weights_norm") && g.kv("deepseek41.expert_weights_norm")->type == ms::KvType::BOOL &&
        g.kv("deepseek41.expert_weights_norm")->u == 1, "bool");
  CHECK(g.get_f64("deepseek41.expert_weights_scale") == 1.5, "f32 scalar");
  CHECK(g.get_arr_str("tokenizer.ggml.tokens").size() == 129280, "tokens %zu", g.get_arr_str("tokenizer.ggml.tokens").size());
  CHECK(g.get_arr_str("tokenizer.ggml.merges").size() == 127741, "merges");
  CHECK(g.get_arr_i64("tokenizer.ggml.token_type").size() == 129280, "token_type");
  auto tm = g.get_arr_i64("deepseek41.engram.token_map");
  CHECK(tm.size() == 129280 && tm[7] == 7, "token_map");
  auto mult = g.get_arr_i64("deepseek41.ple.layer_multipliers");
  CHECK(mult.size() == 8 && mult[0] == 76632096046245LL && mult[7] == 82619226485591LL, "multipliers");
  auto ho = g.get_arr_i64("deepseek41.ple.head_offsets");
  CHECK(ho.size() == 48 && ho[1] == 16000057, "head_offsets");
  auto cr = g.get_arr_i64("deepseek41.attention.compress_ratios");
  CHECK(cr.size() == 43 && cr[0] == 0 && cr[2] == 2 && cr[39] == 1, "compress_ratios");
  auto clamp = g.get_arr_f32("deepseek41.swiglu_clamp_exp");
  CHECK(clamp.size() == 40 && clamp[0] == 10.0f, "f32 array");
  CHECK(g.get_i64("split.count") == g.n_splits(), "split.count");
  CHECK(g.get_str("tokenizer.chat_template").size() > 1000, "chat template");
  const auto* pe = g.find("per_layer_token_embd.weight");
  CHECK(pe && pe->row_bytes() == ms::type_bytes(pe->type, 256) && pe->ne[1] == 768022850, "engram table");

  printf("test_gguf: parsed %d splits, %zu tensors, %zu kv in %.1f ms; %zu/%zu tensor rows match docs/tensors.txt; %s\n",
         g.n_splits(), g.tensors().size(), g.keys().size(), ms_parse, ok, n, fails ? "FAILED" : "OK");
  return fails ? 1 : 0;
}
