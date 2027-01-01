#include "tok/json.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace ms::json {

static const Value kNull;
static const std::string kEmptyString;
static const Value::Array kEmptyArray;
static const Value::Object kEmptyObject;

Value::Value(long long v) : v_(std::in_place_type<int64_t>, static_cast<int64_t>(v)) {}
Value::Value(double v) : v_(std::in_place_type<double>, v) {}

Value Value::number_text(std::string text, double v, bool is_int) {
  if (is_int) {
    int64_t iv = 0;
    auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), iv);
    if (ec == std::errc{} && ptr == text.data() + text.size()) {
      return Value(static_cast<long long>(iv));
    }
    Value r;
    r.v_.emplace<BigInt>(BigInt{std::move(text)});
    return r;
  }
  return Value(v);
}

double Value::as_double(double d) const {
  if (const auto* iv = std::get_if<int64_t>(&v_)) return static_cast<double>(*iv);
  if (const auto* dv = std::get_if<double>(&v_)) return *dv;
  if (const auto* bi = std::get_if<BigInt>(&v_)) return std::strtod(bi->text.c_str(), nullptr);
  return d;
}

long long Value::as_int(long long d) const {
  if (const auto* iv = std::get_if<int64_t>(&v_)) return static_cast<long long>(*iv);
  if (std::holds_alternative<BigInt>(v_)) return d;
  const auto* dv = std::get_if<double>(&v_);
  if (!dv) return d;
  const double n = *dv;
  if (!std::isfinite(n)) return d;
  // Exact UB-free bounds for 64-bit signed integer: [-2^63, 2^63).
  constexpr double kMinI64 = -9223372036854775808.0;
  constexpr double kMaxI64Excl = 9223372036854775808.0;
  if (n < kMinI64 || n >= kMaxI64Excl) return d;
  return static_cast<long long>(n);
}

bool Value::truthy() const {
  return std::visit(
      [](const auto& x) -> bool {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, std::monostate>) return false;
        else if constexpr (std::is_same_v<T, bool>) return x;
        else if constexpr (std::is_same_v<T, int64_t>) return x != 0;
        else if constexpr (std::is_same_v<T, double>) return x != 0;
        else if constexpr (std::is_same_v<T, BigInt>) return std::strtod(x.text.c_str(), nullptr) != 0;
        else if constexpr (std::is_same_v<T, std::string>) return !x.empty();
        else if constexpr (std::is_same_v<T, Array>) return !x.empty();
        else if constexpr (std::is_same_v<T, Object>) return !x.empty();
      },
      v_);
}

const std::string& Value::str() const {
  if (const auto* s = std::get_if<std::string>(&v_)) return *s;
  return kEmptyString;
}

const Value::Array& Value::arr() const {
  if (const auto* a = std::get_if<Array>(&v_)) return *a;
  return kEmptyArray;
}

Value::Array& Value::arr() {
  if (auto* a = std::get_if<Array>(&v_)) return *a;
  throw std::logic_error("json::Value::arr() called on non-array");
}

const Value::Object& Value::obj() const {
  if (const auto* o = std::get_if<Object>(&v_)) return *o;
  return kEmptyObject;
}

Value::Object& Value::obj() {
  if (auto* o = std::get_if<Object>(&v_)) return *o;
  throw std::logic_error("json::Value::obj() called on non-object");
}

const Value* Value::find(std::string_view k) const {
  const auto* o = std::get_if<Object>(&v_);
  if (!o) return nullptr;
  for (const auto& kv : *o)
    if (kv.first == k) return &kv.second;
  return nullptr;
}
Value* Value::find(std::string_view k) {
  auto* o = std::get_if<Object>(&v_);
  if (!o) return nullptr;
  for (auto& kv : *o)
    if (kv.first == k) return &kv.second;
  return nullptr;
}
const Value& Value::operator[](std::string_view k) const {
  const Value* v = find(k);
  return v ? *v : kNull;
}
void Value::set(std::string_view k, Value v) {
  if (is_null()) v_.emplace<Object>();
  auto* o = std::get_if<Object>(&v_);
  if (!o) return;
  for (auto& kv : *o) {
    if (kv.first == k) { kv.second = std::move(v); return; }
  }
  o->emplace_back(std::string(k), std::move(v));
}
void Value::erase(std::string_view k) {
  auto* o = std::get_if<Object>(&v_);
  if (!o) return;
  for (size_t i = 0; i < o->size(); i++)
    if ((*o)[i].first == k) { o->erase(o->begin() + (long)i); return; }
}

// ---------------- serializer ----------------

std::string py_float_repr(double v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
  if (v == 0) return std::signbit(v) ? "-0.0" : "0.0";
  char buf[64];
  auto res = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::scientific);  // shortest round-trip
  std::string sci(buf, res.ptr);
  bool neg = sci[0] == '-';
  if (neg) sci.erase(0, 1);
  size_t epos = sci.find('e');
  std::string mant = sci.substr(0, epos);
  const char* exp_begin = sci.data() + epos + 1;
  const char* exp_end = sci.data() + sci.size();
  if (exp_begin < exp_end && *exp_begin == '+') ++exp_begin;
  int exp10 = 0;
  std::from_chars(exp_begin, exp_end, exp10);
  std::string digits;
  for (char c : mant)
    if (c != '.') digits += c;
  int decpt = exp10 + 1;  // value = 0.digits * 10^decpt
  std::string out = neg ? "-" : "";
  if (decpt <= -4 || decpt > 16) {
    out += digits[0];
    if (digits.size() > 1) { out += '.'; out += digits.substr(1); }
    char eb[16];
    snprintf(eb, sizeof eb, "e%c%02d", exp10 < 0 ? '-' : '+', exp10 < 0 ? -exp10 : exp10);
    out += eb;
  } else if (decpt <= 0) {
    out += "0.";
    out.append((size_t)(-decpt), '0');
    out += digits;
  } else if ((size_t)decpt >= digits.size()) {
    out += digits;
    out.append((size_t)decpt - digits.size(), '0');
    out += ".0";
  } else {
    out += digits.substr(0, (size_t)decpt);
    out += '.';
    out += digits.substr((size_t)decpt);
  }
  return out;
}

namespace {

constexpr std::array<uint8_t, 256> make_special_char_table() {
  std::array<uint8_t, 256> t{};
  for (int i = 0; i < 0x20; ++i) t[static_cast<size_t>(i)] = 1;
  t[static_cast<unsigned char>('"')] = 1;
  t[static_cast<unsigned char>('\\')] = 1;
  return t;
}

alignas(64) constexpr auto kJsonSpecialChar = make_special_char_table();

inline const char* scan_plain_run(const char* p, const char* e) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    constexpr uint64_t kLo = 0x0101010101010101ULL;
    constexpr uint64_t kHi = 0x8080808080808080ULL;
    constexpr uint64_t kCtrl = 0x2020202020202020ULL;
    constexpr uint64_t kQuote = 0x2222222222222222ULL;
    constexpr uint64_t kSlash = 0x5C5C5C5C5C5C5C5CULL;
    while (static_cast<size_t>(e - p) >= 8) {
      uint64_t w;
      std::memcpy(&w, p, 8);
      const uint64_t xq = w ^ kQuote;
      const uint64_t xs = w ^ kSlash;
      const uint64_t mask = (((w - kCtrl) & ~w) | ((xq - kLo) & ~xq) | ((xs - kLo) & ~xs)) & kHi;
      if (mask != 0) {
        return p + (static_cast<size_t>(std::countr_zero(mask)) >> 3);
      }
      p += 8;
    }
  }
  while (p < e && !kJsonSpecialChar[static_cast<unsigned char>(*p)]) {
    ++p;
  }
  return p;
}

inline size_t sat_add(size_t a, size_t b) noexcept {
  return (std::numeric_limits<size_t>::max() - a < b) ? std::numeric_limits<size_t>::max() : (a + b);
}

size_t estimate_dump_size(const Value& v, int depth = 0) noexcept {
  if (depth > 256) return 0;
  switch (v.type()) {
    case Type::Null: return 4;
    case Type::Bool: return v.as_bool() ? 4 : 5;
    case Type::Number: return 8;
    case Type::String: return sat_add(v.str().size(), 2);
    case Type::Array: {
      const auto& a = v.arr();
      if (a.empty()) return 2;
      size_t total = 2;
      if (a.size() > 1) {
        const size_t seps = a.size() - 1;
        total = sat_add(total, (seps > std::numeric_limits<size_t>::max() / 2)
                                   ? std::numeric_limits<size_t>::max()
                                   : seps * 2);
      }
      for (const auto& elem : a) {
        total = sat_add(total, estimate_dump_size(elem, depth + 1));
      }
      return total;
    }
    case Type::Object: {
      const auto& o = v.obj();
      if (o.empty()) return 2;
      size_t total = 2;
      if (o.size() > 1) {
        const size_t seps = o.size() - 1;
        total = sat_add(total, (seps > std::numeric_limits<size_t>::max() / 2)
                                   ? std::numeric_limits<size_t>::max()
                                   : seps * 2);
      }
      for (const auto& kv : o) {
        total = sat_add(total, sat_add(kv.first.size(), 4));
        total = sat_add(total, estimate_dump_size(kv.second, depth + 1));
      }
      return total;
    }
  }
  return 0;
}

}  // namespace

void dump_string(std::string& out, std::string_view s) {
  static constexpr char kHex[] = "0123456789abcdef";
  if (out.empty() && s.size() <= out.max_size() - 2) {
    out.reserve(s.size() + 2);
  }
  out.push_back('"');
  const char* p = s.data();
  const char* const e = p + s.size();
  while (p < e) {
    const char* q = scan_plain_run(p, e);
    if (q > p) {
      out.append(p, static_cast<size_t>(q - p));
      p = q;
    }
    if (p >= e) break;
    const unsigned char c = static_cast<unsigned char>(*p++);
    switch (c) {
      case '"': out.append("\\\"", 2); break;
      case '\\': out.append("\\\\", 2); break;
      case '\n': out.append("\\n", 2); break;
      case '\r': out.append("\\r", 2); break;
      case '\t': out.append("\\t", 2); break;
      case '\b': out.append("\\b", 2); break;
      case '\f': out.append("\\f", 2); break;
      default: {
        char b[6] = {'\\', 'u', '0', '0', kHex[(c >> 4) & 0xF], kHex[c & 0xF]};
        out.append(b, 6);
        break;
      }
    }
  }
  out.push_back('"');
}

void Value::dump_to(std::string& out) const {
  std::visit(
      [&out](const auto& x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
          out += "null";
        } else if constexpr (std::is_same_v<T, bool>) {
          out += x ? "true" : "false";
        } else if constexpr (std::is_same_v<T, int64_t>) {
          char buf[32];
          auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), x);
          out.append(buf, ptr);
        } else if constexpr (std::is_same_v<T, double>) {
          out += py_float_repr(x);
        } else if constexpr (std::is_same_v<T, BigInt>) {
          out += x.text;
        } else if constexpr (std::is_same_v<T, std::string>) {
          dump_string(out, x);
        } else if constexpr (std::is_same_v<T, Array>) {
          out += '[';
          for (size_t i = 0; i < x.size(); i++) {
            if (i) out += ", ";
            x[i].dump_to(out);
          }
          out += ']';
        } else if constexpr (std::is_same_v<T, Object>) {
          out += '{';
          for (size_t i = 0; i < x.size(); i++) {
            if (i) out += ", ";
            dump_string(out, x[i].first);
            out += ": ";
            x[i].second.dump_to(out);
          }
          out += '}';
        }
      },
      v_);
}

std::string Value::dump() const {
  std::string s;
  const size_t est = estimate_dump_size(*this);
  if (est > 0 && est <= s.max_size()) {
    s.reserve(est);
  }
  dump_to(s);
  return s;
}

// ---------------- parser ----------------

namespace {

struct KeyHash {
  uint64_t seed = 0;
  KeyHash() = default;
  explicit KeyHash(uint64_t s) : seed(s) {}
  size_t operator()(std::string_view s) const noexcept {
    uint64_t h = 1469598103934665603ull ^ seed;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    h ^= seed;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return (size_t)h;
  }
};

inline uint64_t next_hash_seed() {
  thread_local uint64_t state = [] {
    std::random_device rd;
    uint64_t a = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    uint64_t b = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    return a ^ (b * 0x9e3779b97f4a7c15ull);
  }();
  uint64_t z = (state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

struct Parser {
  const char* p;
  const char* b;
  const char* e;
  std::string err;
  ParseOptions opt;
  int depth = 0;
  size_t nodes = 0;
  uint64_t hash_seed = 0;

  bool fail(const char* m) {
    if (err.empty()) err = std::string(m) + " at offset " + std::to_string(p - b);
    return false;
  }
  void ws() {
    while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
  }
  static void put_utf8(std::string& s, uint32_t cp) {
    if (cp < 0x80) s += (char)cp;
    else if (cp < 0x800) { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
    else if (cp < 0x10000) { s += (char)(0xE0 | (cp >> 12)); s += (char)(0x80 | ((cp >> 6) & 63)); s += (char)(0x80 | (cp & 63)); }
    else { s += (char)(0xF0 | (cp >> 18)); s += (char)(0x80 | ((cp >> 12) & 63)); s += (char)(0x80 | ((cp >> 6) & 63)); s += (char)(0x80 | (cp & 63)); }
  }
  bool hex4(uint32_t& v) {
    if (e - p < 4) return fail("bad \\u escape");
    v = 0;
    for (int i = 0; i < 4; i++) {
      char c = *p++;
      v <<= 4;
      if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
      else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
      else return fail("bad hex digit");
    }
    return true;
  }
  bool string(std::string& s) {
    p++;  // opening quote
    const char* q = scan_plain_run(p, e);
    if (q < e && *q == '"') {
      s.append(p, static_cast<size_t>(q - p));
      p = q + 1;
      return true;
    }
    if (q >= e) {
      p = q;
      return fail("unterminated string");
    }
    if (static_cast<unsigned char>(*q) < 0x20) {
      p = q;
      return fail("unescaped control character");
    }
    const size_t first_span = static_cast<size_t>(q - p);
    const size_t remaining = static_cast<size_t>(e - q);
    const size_t extra = std::min<size_t>(remaining, std::min<size_t>(std::max<size_t>(first_span, 64), 4096));
    s.reserve(first_span + extra);
    s.append(p, first_span);
    p = q;
    while (true) {
      p++;  // backslash
      if (p >= e) return fail("bad escape");
      char c = *p++;
      switch (c) {
        case '"': s += '"'; break;
        case '\\': s += '\\'; break;
        case '/': s += '/'; break;
        case 'b': s += '\b'; break;
        case 'f': s += '\f'; break;
        case 'n': s += '\n'; break;
        case 'r': s += '\r'; break;
        case 't': s += '\t'; break;
        case 'u': {
          uint32_t cp;
          if (!hex4(cp)) return false;
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (e - p < 6 || p[0] != '\\' || p[1] != 'u') return fail("lone high surrogate");
            p += 2;
            uint32_t lo;
            if (!hex4(lo)) return false;
            if (lo < 0xDC00 || lo > 0xDFFF) return fail("lone high surrogate");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            return fail("lone low surrogate");
          }
          put_utf8(s, cp);
          break;
        }
        default: return fail("bad escape");
      }
      q = scan_plain_run(p, e);
      if (q > p) {
        s.append(p, static_cast<size_t>(q - p));
        p = q;
      }
      if (p >= e) return fail("unterminated string");
      if (static_cast<unsigned char>(*p) < 0x20) return fail("unescaped control character");
      if (*p == '"') { p++; return true; }
    }
  }
  bool number(Value& out) {
    const char* s = p;
    bool is_int = true;
    if (p < e && *p == '-') p++;
    if (opt.allow_non_finite && e - p >= 8 && memcmp(p, "Infinity", 8) == 0) {
      p += 8;
      out = Value(*s == '-' ? -INFINITY : INFINITY);
      return true;
    }
    if (p >= e || !(*p >= '0' && *p <= '9')) return fail("bad number");
    if (*p == '0') {
      p++;
      if (p < e && *p >= '0' && *p <= '9') return fail("leading zero in number");
    } else {
      while (p < e && *p >= '0' && *p <= '9') p++;
    }
    if (p < e && *p == '.') {
      is_int = false;
      p++;
      if (p >= e || !(*p >= '0' && *p <= '9')) return fail("trailing decimal point");
      while (p < e && *p >= '0' && *p <= '9') p++;
    }
    if (p < e && (*p == 'e' || *p == 'E')) {
      is_int = false;
      p++;
      if (p < e && (*p == '+' || *p == '-')) p++;
      if (p >= e || !(*p >= '0' && *p <= '9')) return fail("empty exponent");
      while (p < e && *p >= '0' && *p <= '9') p++;
    }
    if (is_int) {
      int64_t iv = 0;
      auto [ptr, ec] = std::from_chars(s, p, iv);
      if (ec == std::errc{} && ptr == p) {
        out = Value(static_cast<long long>(iv));
      } else {
        std::string text(s, p);
        if (text == "-0") text = "0";
        out = Value::number_text(std::move(text), 0.0, true);
      }
    } else {
      double v = 0.0;
      const size_t len = static_cast<size_t>(p - s);
      if (len < 64) {
        char buf[64];
        memcpy(buf, s, len);
        buf[len] = '\0';
        v = strtod(buf, nullptr);
      } else {
        std::string text(s, p);
        v = strtod(text.c_str(), nullptr);
      }
      if (!opt.allow_non_finite && !std::isfinite(v)) return fail("number out of range");
      out = Value(v);
    }
    return true;
  }
  bool value(Value& out) {
    ws();
    if (p >= e) return fail("unexpected end");
    if (nodes >= opt.max_nodes) return fail("too many JSON nodes");
    nodes++;
    if (depth >= opt.max_depth) return fail("nesting too deep");
    depth++;
    bool ok = true;
    char c = *p;
    if (c == '{') {
      p++;
      out = Value::object();
      ws();
      if (p < e && *p == '}') { p++; }
      else {
        constexpr size_t kSmallObjectLimit = 16;
        constexpr size_t kNotFound = std::numeric_limits<size_t>::max();
        using KeyMap = std::unordered_map<std::string, size_t, KeyHash>;
        std::optional<KeyMap> key_idx;
        auto& obj = out.obj();
        while (true) {
          ws();
          if (p >= e || *p != '"') { ok = fail("expected key"); break; }
          std::string k;
          if (!string(k)) { ok = false; break; }
          size_t dup_idx = kNotFound;
          if (!key_idx) {
            for (size_t i = 0; i < obj.size(); i++) {
              if (obj[i].first == k) { dup_idx = i; break; }
            }
          } else {
            auto it = key_idx->find(k);
            if (it != key_idx->end()) dup_idx = it->second;
          }
          if (dup_idx == kNotFound && obj.size() >= opt.max_object_keys) {
            ok = fail("too many object keys");
            break;
          }
          ws();
          if (p >= e || *p != ':') { ok = fail("expected ':'"); break; }
          p++;
          Value v;
          if (!value(v)) { ok = false; break; }
          if (dup_idx != kNotFound) {
            obj[dup_idx].second = std::move(v);  // duplicate keys: last wins (Python)
          } else if (!key_idx) {
            if (obj.size() < kSmallObjectLimit) {
              obj.emplace_back(std::move(k), std::move(v));
            } else {
              auto& map = key_idx.emplace(0, KeyHash(hash_seed));
              map.reserve(kSmallObjectLimit * 2);
              for (size_t i = 0; i < obj.size(); i++) map.emplace(obj[i].first, i);
              size_t idx = obj.size();
              map.emplace(k, idx);
              obj.emplace_back(std::move(k), std::move(v));
            }
          } else {
            size_t idx = obj.size();
            key_idx->emplace(k, idx);
            obj.emplace_back(std::move(k), std::move(v));
          }
          ws();
          if (p < e && *p == ',') { p++; continue; }
          if (p < e && *p == '}') { p++; break; }
          ok = fail("expected ',' or '}'");
          break;
        }
      }
    } else if (c == '[') {
      p++;
      out = Value::array();
      ws();
      if (p < e && *p == ']') { p++; }
      else {
        while (true) {
          Value v;
          if (!value(v)) { ok = false; break; }
          out.push_back(std::move(v));
          ws();
          if (p < e && *p == ',') { p++; continue; }
          if (p < e && *p == ']') { p++; break; }
          ok = fail("expected ',' or ']'");
          break;
        }
      }
    } else if (c == '"') {
      std::string s;
      ok = string(s);
      out = Value(std::move(s));
    } else if (c == 't' && e - p >= 4 && memcmp(p, "true", 4) == 0) { p += 4; out = Value(true); }
    else if (c == 'f' && e - p >= 5 && memcmp(p, "false", 5) == 0) { p += 5; out = Value(false); }
    else if (c == 'n' && e - p >= 4 && memcmp(p, "null", 4) == 0) { p += 4; out = Value(); }
    else if (opt.allow_non_finite && c == 'N' && e - p >= 3 && memcmp(p, "NaN", 3) == 0) {
      p += 3;
      out = Value(NAN);
    } else if (opt.allow_non_finite && c == 'I' && e - p >= 8 && memcmp(p, "Infinity", 8) == 0) {
      p += 8;
      out = Value(INFINITY);
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      ok = number(out);
    } else {
      ok = fail("unexpected character");
    }
    depth--;
    return ok;
  }
};
}  // namespace

bool parse(std::string_view text, Value& out, std::string* err, const ParseOptions& opt) {
  Parser ps{text.data(), text.data(), text.data() + text.size(), {}, opt, 0, 0, next_hash_seed()};
  bool ok = ps.value(out);
  if (ok) {
    ps.ws();
    if (ps.p != ps.e) ok = ps.fail("trailing characters");
  }
  if (!ok && err) *err = ps.err;
  return ok;
}

Value parse_or_null(std::string_view text) {
  Value v;
  if (!parse(text, v)) return Value();
  return v;
}

}  // namespace ms::json
