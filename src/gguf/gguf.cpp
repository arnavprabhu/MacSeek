#include "gguf/gguf.hpp"
#include "core/model_path.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <regex>
#include <stdexcept>

namespace ms {

static const struct { GType t; TypeInfo i; } kTypes[] = {
    {GType::F32, {"F32", 1, 4}},         {GType::F16, {"F16", 1, 2}},         {GType::Q4_0, {"Q4_0", 32, 18}},
    {GType::Q4_1, {"Q4_1", 32, 20}},     {GType::Q5_0, {"Q5_0", 32, 22}},     {GType::Q5_1, {"Q5_1", 32, 24}},
    {GType::Q8_0, {"Q8_0", 32, 34}},     {GType::Q8_1, {"Q8_1", 32, 36}},     {GType::Q2_K, {"Q2_K", 256, 84}},
    {GType::Q3_K, {"Q3_K", 256, 110}},   {GType::Q4_K, {"Q4_K", 256, 144}},   {GType::Q5_K, {"Q5_K", 256, 176}},
    {GType::Q6_K, {"Q6_K", 256, 210}},   {GType::Q8_K, {"Q8_K", 256, 292}},   {GType::IQ2_XXS, {"IQ2_XXS", 256, 66}},
    {GType::IQ2_XS, {"IQ2_XS", 256, 74}}, {GType::IQ3_XXS, {"IQ3_XXS", 256, 98}}, {GType::IQ1_S, {"IQ1_S", 256, 50}},
    {GType::IQ4_NL, {"IQ4_NL", 32, 18}}, {GType::IQ3_S, {"IQ3_S", 256, 110}}, {GType::IQ2_S, {"IQ2_S", 256, 82}},
    {GType::IQ4_XS, {"IQ4_XS", 256, 136}}, {GType::I8, {"I8", 1, 1}},        {GType::I16, {"I16", 1, 2}},
    {GType::I32, {"I32", 1, 4}},         {GType::I64, {"I64", 1, 8}},         {GType::F64, {"F64", 1, 8}},
    {GType::IQ1_M, {"IQ1_M", 256, 56}},  {GType::BF16, {"BF16", 1, 2}},       {GType::TQ1_0, {"TQ1_0", 256, 54}},
    {GType::TQ2_0, {"TQ2_0", 256, 66}},  {GType::MXFP4, {"MXFP4", 32, 17}},  {GType::Q1_0, {"Q1_0", 128, 18}},
    {GType::F8_E4M3, {"F8_E4M3", 1, 1}},
};

const TypeInfo* type_info(GType t) {
  for (auto& e : kTypes) if (e.t == t) return &e.i;
  return nullptr;
}
const char* type_name(GType t) { auto* i = type_info(t); return i ? i->name : "?"; }
uint64_t type_bytes(GType t, uint64_t n) {
  auto* i = type_info(t);
  if (!i) return 0;
  if (n % i->blck != 0) throw std::runtime_error("gguf: element count not divisible by block size");
  uint64_t blocks = n / i->blck;
  if (blocks > std::numeric_limits<uint64_t>::max() / i->bytes)
    throw std::runtime_error("gguf: tensor byte size overflow");
  return blocks * i->bytes;
}
int64_t TensorInfo::nelements() const {
  int64_t prod = 1;
  for (int d = 0; d < 4; d++) {
    if (ne[d] <= 0) throw std::runtime_error("gguf: non-positive tensor dimension");
    if (prod > std::numeric_limits<int64_t>::max() / ne[d])
      throw std::runtime_error("gguf: tensor element count overflow");
    prod *= ne[d];
  }
  return prod;
}
uint64_t TensorInfo::row_bytes() const {
  if (ne[0] <= 0) throw std::runtime_error("gguf: non-positive tensor dimension");
  return type_bytes(type, (uint64_t)ne[0]);
}

size_t KvValue::size() const {
  if (type != KvType::ARR) return 0;
  return ai.size() + af.size() + as.size() + aa.size();
}
bool KvValue::is_int() const {
  KvType t = type == KvType::ARR ? arr_type : type;
  return t != KvType::F32 && t != KvType::F64 && t != KvType::STR && t != KvType::ARR;
}
bool KvValue::is_float() const { KvType t = type == KvType::ARR ? arr_type : type; return t == KvType::F32 || t == KvType::F64; }

long long pread_full(int fd, void* dst, size_t len, uint64_t off) {
  size_t got = 0;
  while (got < len) {
    ssize_t r = pread(fd, (char*)dst + got, len - got, (off_t)(off + got));
    if (r < 0) { if (errno == EINTR) continue; return -1; }
    if (r == 0) break;
    got += (size_t)r;
  }
  return (long long)got;
}

// ---- buffered sequential reader over pread (headers are a few MB; no mmap) ----
namespace {
struct ScopedFd {
  int fd = -1;
  explicit ScopedFd(int f) : fd(f) {}
  ~ScopedFd() { if (fd >= 0) close(fd); }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
};

struct Reader {
  int fd;
  uint64_t pos = 0;
  uint64_t fsize = 0;
  std::vector<char> buf;
  uint64_t buf_pos = 0;
  size_t buf_len = 0;
  std::string path;
  bool ok = true;
  std::string err;

  Reader(int fd, const std::string& p, uint64_t file_size)
      : fd(fd),
        fsize(file_size),
        buf((size_t)std::min<uint64_t>(std::max<uint64_t>(file_size, 4096), 4ull << 20)),
        path(p) {}

  uint64_t remaining() const { return pos <= fsize ? fsize - pos : 0; }

  bool fail(const char* what) {
    if (ok) {
      ok = false;
      err = path + ": parse error (" + what + ") at offset " + std::to_string(pos);
    }
    return false;
  }

  bool read(void* dst, size_t n) {
    if (!ok) return false;
    char* d = (char*)dst;
    while (n) {
      if (pos < buf_pos || pos >= buf_pos + buf_len) {
        long long r = pread_full(fd, buf.data(), buf.size(), pos);
        if (r <= 0) return fail("unexpected EOF");
        buf_pos = pos;
        buf_len = (size_t)r;
      }
      size_t avail = (size_t)(buf_pos + buf_len - pos), take = avail < n ? avail : n;
      memcpy(d, buf.data() + (pos - buf_pos), take);
      d += take;
      n -= take;
      pos += take;
    }
    return true;
  }
  bool skip_bytes(uint64_t n) {
    if (!ok) return false;
    if (n > fsize || pos > fsize - n) return fail("unexpected EOF");
    pos += n;
    return true;
  }

  template <class T> bool get(T& v) { return read(&v, sizeof v); }

  bool str(std::string& s) {
    uint64_t n = 0;
    if (!get(n)) return false;
    if (n > (1ull << 30)) return fail("string too long");
    if (n > fsize || pos > fsize - n) return fail("unexpected EOF");
    s.resize((size_t)n);
    if (n && !read(s.data(), (size_t)n)) return false;
    return true;
  }
};

constexpr int kMaxArrayDepth = 16;

size_t scalar_size(KvType t) {
  switch (t) {
    case KvType::U8:
    case KvType::I8:
    case KvType::BOOL: return 1;
    case KvType::U16:
    case KvType::I16: return 2;
    case KvType::U32:
    case KvType::I32:
    case KvType::F32: return 4;
    case KvType::U64:
    case KvType::I64:
    case KvType::F64: return 8;
    default: return 0;
  }
}

bool skip_str(Reader& r) {
  uint64_t n = 0;
  if (!r.get(n)) return false;
  if (n > (1ull << 30)) return r.fail("string too long");
  return r.skip_bytes(n);
}

bool skip_value(Reader& r, KvType t, int depth = 0) {
  if (depth >= kMaxArrayDepth) return r.fail("nested array too deep");
  if (t == KvType::STR) return skip_str(r);
  if (t == KvType::ARR) {
    uint32_t raw_at = 0;
    uint64_t n = 0;
    if (!r.get(raw_at) || !r.get(n)) return false;
    if (n > (1ull << 32)) return r.fail("array too long");
    KvType at = (KvType)raw_at;
    uint64_t rem = r.remaining();
    if (size_t sz = scalar_size(at)) {
      if (n > UINT64_MAX / sz || n > rem / sz) return r.fail("array too long");
      return r.skip_bytes(n * sz);
    }
    if (at == KvType::STR) {
      if (n > rem / 8) return r.fail("unexpected EOF");
      for (uint64_t k = 0; k < n; k++) if (!skip_str(r)) return false;
      return true;
    }
    if (at == KvType::ARR) {
      if (n > rem / 12) return r.fail("unexpected EOF");
      for (uint64_t k = 0; k < n; k++) if (!skip_value(r, KvType::ARR, depth + 1)) return false;
      return true;
    }
    return r.fail("bad array element type");
  }
  if (size_t sz = scalar_size(t)) return r.skip_bytes(sz);
  return r.fail("bad scalar type");
}

bool read_int_scalar(Reader& r, KvType t, int64_t& out) {
  switch (t) {
    case KvType::U8: { uint8_t x = 0; if (!r.get(x)) return false; out = (int64_t)x; return true; }
    case KvType::I8: { int8_t x = 0; if (!r.get(x)) return false; out = (int64_t)x; return true; }
    case KvType::U16: { uint16_t x = 0; if (!r.get(x)) return false; out = (int64_t)x; return true; }
    case KvType::I16: { int16_t x = 0; if (!r.get(x)) return false; out = (int64_t)x; return true; }
    case KvType::U32: { uint32_t x = 0; if (!r.get(x)) return false; out = (int64_t)x; return true; }
    case KvType::I32: { int32_t x = 0; if (!r.get(x)) return false; out = (int64_t)x; return true; }
    case KvType::U64: { uint64_t x = 0; if (!r.get(x)) return false; out = (int64_t)x; return true; }
    case KvType::I64: { int64_t x = 0; if (!r.get(x)) return false; out = x; return true; }
    case KvType::BOOL: { uint8_t x = 0; if (!r.get(x)) return false; out = x ? 1 : 0; return true; }
    default: return r.fail("bad scalar type");
  }
}

bool read_scalar(Reader& r, KvType t, KvValue& v) {
  v.type = t;
  switch (t) {
    case KvType::U8: { uint8_t x = 0; if (!r.get(x)) return false; v.u = x; v.i = (int64_t)v.u; break; }
    case KvType::I8: { int8_t x = 0; if (!r.get(x)) return false; v.i = x; v.u = (uint64_t)v.i; break; }
    case KvType::U16: { uint16_t x = 0; if (!r.get(x)) return false; v.u = x; v.i = (int64_t)v.u; break; }
    case KvType::I16: { int16_t x = 0; if (!r.get(x)) return false; v.i = x; v.u = (uint64_t)v.i; break; }
    case KvType::U32: { uint32_t x = 0; if (!r.get(x)) return false; v.u = x; v.i = (int64_t)v.u; break; }
    case KvType::I32: { int32_t x = 0; if (!r.get(x)) return false; v.i = x; v.u = (uint64_t)v.i; break; }
    case KvType::U64: { uint64_t x = 0; if (!r.get(x)) return false; v.u = x; v.i = (int64_t)v.u; break; }
    case KvType::I64: { int64_t x = 0; if (!r.get(x)) return false; v.i = x; v.u = (uint64_t)v.i; break; }
    case KvType::BOOL: { uint8_t x = 0; if (!r.get(x)) return false; v.u = x ? 1 : 0; v.i = (int64_t)v.u; break; }
    case KvType::F32: { float x = 0; if (!r.get(x)) return false; v.f = x; return true; }
    case KvType::F64: { double x = 0; if (!r.get(x)) return false; v.f = x; return true; }
    case KvType::STR: return r.str(v.s);
    default: return r.fail("bad scalar type");
  }
  v.f = (t == KvType::U64) ? (double)v.u : (double)v.i;
  return true;
}

bool read_value(Reader& r, KvType t, KvValue& v, int depth = 0) {
  if (t != KvType::ARR) return read_scalar(r, t, v);
  if (depth >= kMaxArrayDepth) return r.fail("nested array too deep");
  v.type = KvType::ARR;
  uint32_t raw_at = 0;
  uint64_t n = 0;
  if (!r.get(raw_at) || !r.get(n)) return false;
  v.arr_type = (KvType)raw_at;
  if (n > (1ull << 32)) return r.fail("array too long");
  uint64_t rem = r.remaining();
  switch (v.arr_type) {
    case KvType::STR:
      if (n > rem / 8) return r.fail("unexpected EOF");
      v.as.resize((size_t)n);
      for (uint64_t k = 0; k < n; k++) if (!r.str(v.as[(size_t)k])) return false;
      return true;
    case KvType::F32:
      if (n > rem / 4) return r.fail("unexpected EOF");
      v.af.resize((size_t)n);
      for (uint64_t k = 0; k < n; k++) { float x = 0; if (!r.get(x)) return false; v.af[(size_t)k] = x; }
      return true;
    case KvType::F64:
      if (n > rem / 8) return r.fail("unexpected EOF");
      v.af.resize((size_t)n);
      for (uint64_t k = 0; k < n; k++) { double x = 0; if (!r.get(x)) return false; v.af[(size_t)k] = x; }
      return true;
    case KvType::ARR:
      if (n > rem / 12) return r.fail("unexpected EOF");
      v.aa.resize((size_t)n);
      for (uint64_t k = 0; k < n; k++) if (!read_value(r, KvType::ARR, v.aa[(size_t)k], depth + 1)) return false;
      return true;
    default: {
      size_t sz = scalar_size(v.arr_type);
      if (!sz) return r.fail("bad array element type");
      if (n > rem / sz) return r.fail("unexpected EOF");
      v.ai.resize((size_t)n);
      for (uint64_t k = 0; k < n; k++) if (!read_int_scalar(r, v.arr_type, v.ai[(size_t)k])) return false;
      return true;
    }
  }
}

[[noreturn]] void throw_parse(const std::string& msg) {
  throw std::runtime_error("gguf: " + msg);
}
}  // namespace

bool read_gguf_metadata(const std::string& path,
                        const std::unordered_set<std::string>* keys,
                        std::unordered_map<std::string, KvValue>& out,
                        std::string* err) {
  out.clear();
  auto set_err = [&](const std::string& msg) {
    if (err) *err = msg;
    return false;
  };
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) return set_err(path + ": cannot open: " + strerror(errno));
  ScopedFd sfd(fd);
  struct stat st;
  if (fstat(fd, &st) != 0) return set_err(path + ": stat failed: " + strerror(errno));
  if (st.st_size < 0) return set_err(path + ": invalid file size");

  Reader r(fd, path, (uint64_t)st.st_size);
  char magic[4];
  if (!r.read(magic, 4)) return set_err(r.err);
  if (memcmp(magic, "GGUF", 4) != 0) { r.fail("bad magic"); return set_err(r.err); }
  uint32_t ver = 0;
  if (!r.get(ver)) return set_err(r.err);
  if (ver < 2) { r.fail("unsupported version"); return set_err(r.err); }
  uint64_t nt = 0, nkv = 0;
  if (!r.get(nt) || !r.get(nkv)) return set_err(r.err);
  (void)nt;
  if (nkv > r.remaining() / 12) { r.fail("unexpected EOF"); return set_err(r.err); }

  for (uint64_t k = 0; k < nkv; k++) {
    std::string key;
    uint32_t raw_t = 0;
    if (!r.str(key) || !r.get(raw_t)) return set_err(r.err);
    KvType t = (KvType)raw_t;
    bool want = (!keys || keys->count(key)) && !out.count(key);
    if (!want) {
      if (!skip_value(r, t)) return set_err(r.err);
    } else {
      KvValue v;
      if (!read_value(r, t, v)) return set_err(r.err);
      out.emplace(std::move(key), std::move(v));
    }
  }
  return true;
}

bool Gguf::exists(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; }

std::string Gguf::default_model_path() {
  if (const char* e = getenv("MACSEEK_MODEL")) if (*e) return e;
  return ms::default_model_split1();
}

std::vector<std::string> Gguf::expand_splits(const std::string& path) {
  static const std::regex re("^(.*)-([0-9]{5})-of-([0-9]{5})\\.gguf$");
  std::smatch m;
  if (!std::regex_match(path, m, re)) return {path};
  int n = std::stoi(m[3].str());
  if (n <= 0 || n > 1024) {
    throw std::runtime_error("gguf: invalid split count " + std::to_string(n) + " in " + path);
  }
  std::vector<std::string> out;
  char tail[64];
  for (int i = 1; i <= n; i++) {
    snprintf(tail, sizeof tail, "-%05d-of-%05d.gguf", i, n);
    out.push_back(m[1].str() + tail);
  }
  return out;
}

Gguf::Gguf(const std::string& path) : Gguf(expand_splits(path)) {}

Gguf::Gguf(const std::vector<std::string>& paths) {
  try {
    files_.resize(paths.size());
    for (size_t i = 0; i < paths.size(); i++) {
      File& f = files_[i];
      f.path = paths[i];
      f.fd = open(f.path.c_str(), O_RDONLY);
      f.fd_nc = open(f.path.c_str(), O_RDONLY);
      if (f.fd < 0 || f.fd_nc < 0) {
        int err = errno;
        throw std::runtime_error("gguf: cannot open " + f.path + ": " + strerror(err));
      }
#ifdef F_NOCACHE
      fcntl(f.fd_nc, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
      fcntl(f.fd_nc, F_RDAHEAD, 0);
#endif
#if !defined(F_NOCACHE) && defined(__linux__)
      posix_fadvise(f.fd_nc, 0, 0, POSIX_FADV_DONTNEED);
#endif
      struct stat st;
      if (fstat(f.fd, &st) != 0 || st.st_size < 0) {
        int err = errno;
        throw std::runtime_error("gguf: cannot stat " + f.path + ": " + strerror(err));
      }
      f.size = (uint64_t)st.st_size;
      parse_file((int)i);
    }
    for (size_t i = 0; i < tensors_.size(); i++) tindex_[tensors_[i].name] = i;
  } catch (...) {
    for (auto& f : files_) {
      if (f.fd >= 0) { close(f.fd); f.fd = -1; }
      if (f.fd_nc >= 0) { close(f.fd_nc); f.fd_nc = -1; }
    }
    throw;
  }
}

Gguf::~Gguf() {
  for (auto& f : files_) { if (f.fd >= 0) close(f.fd); if (f.fd_nc >= 0) close(f.fd_nc); }
}

void Gguf::parse_file(int split) {
  File& f = files_[split];
  Reader r(f.fd, f.path, f.size);
  char magic[4];
  if (!r.read(magic, 4)) throw_parse(r.err);
  if (memcmp(magic, "GGUF", 4) != 0) { r.fail("bad magic"); throw_parse(r.err); }
  uint32_t ver = 0;
  if (!r.get(ver)) throw_parse(r.err);
  if (ver < 2) { r.fail("unsupported version"); throw_parse(r.err); }
  if (split == 0) version_ = ver;
  uint64_t nt = 0, nkv = 0;
  if (!r.get(nt) || !r.get(nkv)) throw_parse(r.err);
  if (nkv > r.remaining() / 12) { r.fail("unexpected EOF"); throw_parse(r.err); }
  uint32_t align = 32;
  for (uint64_t k = 0; k < nkv; k++) {
    std::string key;
    uint32_t raw_t = 0;
    if (!r.str(key) || !r.get(raw_t)) throw_parse(r.err);
    KvType t = (KvType)raw_t;
    KvValue v;
    if (!read_value(r, t, v)) throw_parse(r.err);
    if (key == "general.alignment") {
      if (v.type == KvType::ARR || v.type == KvType::BOOL || !v.is_int() || v.u == 0 ||
          v.u > std::numeric_limits<uint32_t>::max() || (v.u & (v.u - 1)) != 0) {
        r.fail("invalid general.alignment");
        throw_parse(r.err);
      }
      align = (uint32_t)v.u;
    }
    if (!kv_.count(key)) { kv_order_.push_back(key); kv_.emplace(key, std::move(v)); }
  }
  if (split == 0) align_ = align;
  if (nt > r.remaining() / 32) { r.fail("unexpected EOF"); throw_parse(r.err); }
  size_t first = tensors_.size();
  for (uint64_t k = 0; k < nt; k++) {
    TensorInfo ti;
    uint32_t raw_ndims = 0, raw_type = 0;
    if (!r.str(ti.name) || !r.get(raw_ndims)) throw_parse(r.err);
    ti.n_dims = (int)raw_ndims;
    if (ti.n_dims < 1 || ti.n_dims > 4) { r.fail("bad n_dims"); throw_parse(r.err); }
    for (int d = 0; d < ti.n_dims; d++) {
      uint64_t dim = 0;
      if (!r.get(dim)) throw_parse(r.err);
      if (dim == 0 || dim > (uint64_t)std::numeric_limits<int64_t>::max()) {
        r.fail("bad tensor dim");
        throw_parse(r.err);
      }
      ti.ne[d] = (int64_t)dim;
    }
    if (!r.get(raw_type)) throw_parse(r.err);
    ti.type = (GType)raw_type;
    const TypeInfo* info = type_info(ti.type);
    if (!info) { r.fail("unknown tensor type"); throw_parse(r.err); }
    if ((uint64_t)ti.ne[0] % info->blck != 0) {
      r.fail("tensor row not divisible by block size");
      throw_parse(r.err);
    }
    if (!r.get(ti.offset)) throw_parse(r.err);   // relative for now
    ti.split = split;
    ti.nbytes = type_bytes(ti.type, (uint64_t)ti.nelements());
    tensors_.push_back(std::move(ti));
  }
  uint64_t align64 = align;
  if (r.pos > std::numeric_limits<uint64_t>::max() - (align64 - 1)) {
    r.fail("data offset overflow");
    throw_parse(r.err);
  }
  f.data_off = (r.pos + (align64 - 1)) & ~(align64 - 1);
  for (size_t k = first; k < tensors_.size(); k++) {
    if (tensors_[k].offset > std::numeric_limits<uint64_t>::max() - f.data_off) {
      r.fail("tensor offset overflow");
      throw_parse(r.err);
    }
    tensors_[k].offset += f.data_off;
    if (tensors_[k].offset > f.size || tensors_[k].nbytes > f.size - tensors_[k].offset) {
      r.fail("tensor data past EOF");
      throw_parse(r.err);
    }
  }
}

std::string Gguf::basename(int split) const {
  const std::string& p = files_[split].path;
  size_t s = p.find_last_of('/');
  return s == std::string::npos ? p : p.substr(s + 1);
}

static bool double_to_i64(double x, int64_t& out) {
  if (!std::isfinite(x) || x < -9223372036854775808.0 || x >= 9223372036854775808.0) return false;
  out = (int64_t)x;
  return true;
}

const KvValue* Gguf::kv(const std::string& key) const { auto it = kv_.find(key); return it == kv_.end() ? nullptr : &it->second; }
int64_t Gguf::get_i64(const std::string& key, int64_t d) const {
  auto* v = kv(key);
  if (!v) return d;
  if (v->is_float()) {
    int64_t out = 0;
    return double_to_i64(v->f, out) ? out : d;
  }
  return v->i;
}
double Gguf::get_f64(const std::string& key, double d) const { auto* v = kv(key); return v ? v->f : d; }
std::string Gguf::get_str(const std::string& key, const std::string& d) const { auto* v = kv(key); return v && v->type == KvType::STR ? v->s : d; }
std::vector<int64_t> Gguf::get_arr_i64(const std::string& key) const {
  auto* v = kv(key);
  if (!v || v->type != KvType::ARR) return {};
  if (v->is_float()) {
    std::vector<int64_t> o;
    o.reserve(v->af.size());
    for (double x : v->af) {
      int64_t iv = 0;
      if (!double_to_i64(x, iv)) return {};
      o.push_back(iv);
    }
    return o;
  }
  return v->ai;
}
std::vector<float> Gguf::get_arr_f32(const std::string& key) const {
  auto* v = kv(key);
  std::vector<float> o;
  if (!v || v->type != KvType::ARR) return o;
  if (v->is_float()) for (double x : v->af) o.push_back((float)x);
  else for (int64_t x : v->ai) o.push_back((float)x);
  return o;
}
const std::vector<std::string>& Gguf::get_arr_str(const std::string& key) const {
  static const std::vector<std::string> empty;
  auto* v = kv(key);
  return v && v->type == KvType::ARR ? v->as : empty;
}
const TensorInfo* Gguf::find(const std::string& name) const { auto it = tindex_.find(name); return it == tindex_.end() ? nullptr : &tensors_[it->second]; }
const TensorInfo& Gguf::at(const std::string& name) const {
  auto* t = find(name);
  if (!t) throw std::runtime_error("gguf: tensor '" + name + "' not found");
  return *t;
}

}  // namespace ms
