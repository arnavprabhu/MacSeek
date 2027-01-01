// tests for module tok: tokenizer (vs llama-tokenize oracle ids), detokenizer + streaming UTF-8, JSON,
// chat formatting (DeepSeek encoding.py test vectors), reply parsing, HTTP server with the echo backend.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "core/timer.hpp"
#include "server/http.hpp"
#include "tok/chat.hpp"
#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

static thread_local bool g_track_allocs = false;
static thread_local uint64_t g_alloc_calls = 0;
static thread_local uint64_t g_alloc_bytes = 0;

void* operator new(std::size_t n) {
  if (g_track_allocs) {
    g_alloc_calls++;
    g_alloc_bytes += n;
  }
  void* p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

static int g_fail = 0, g_pass = 0;
#define CHECK(c)                                                          \
  do {                                                                    \
    if (c) g_pass++;                                                      \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } \
  } while (0)
#define CHECK_EQ(a, b)                                                                              \
  do {                                                                                              \
    auto _a = (a); auto _b = (b);                                                                   \
    if (_a == _b) g_pass++;                                                                         \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b); }      \
  } while (0)

static std::string data_dir() {
  std::string f = __FILE__;
  return f.substr(0, f.rfind('/')) + "/data";
}
static bool slurp(const std::string& p, std::string& out) {
  std::ifstream in(p, std::ios::binary);
  if (!in) return false;
  std::stringstream ss;
  ss << in.rdbuf();
  out = ss.str();
  return true;
}
static bool valid_utf8(const std::string& s) { return tok::utf8_sanitize(s) == s; }

// ---------------------------------------------------------------------------------------------------------------
static void test_json() {
  CHECK_EQ(json::py_float_repr(1.0), std::string("1.0"));
  CHECK_EQ(json::py_float_repr(0.1), std::string("0.1"));
  CHECK_EQ(json::py_float_repr(1e-05), std::string("1e-05"));
  CHECK_EQ(json::py_float_repr(0.0001), std::string("0.0001"));
  CHECK_EQ(json::py_float_repr(1e16), std::string("1e+16"));
  CHECK_EQ(json::py_float_repr(1e15), std::string("1000000000000000.0"));
  CHECK_EQ(json::py_float_repr(123456.789), std::string("123456.789"));
  CHECK_EQ(json::py_float_repr(-0.0), std::string("-0.0"));
  CHECK_EQ(json::py_float_repr(1.5e-07), std::string("1.5e-07"));
  CHECK_EQ(json::py_float_repr(1e22), std::string("1e+22"));
  json::Value v;
  std::string err;
  CHECK(json::parse(R"({"b": 1, "a": [true, null, 2.50, "x\u00e9\ud83d\ude00\n\u0001"], "c": {"z": -0, "y": 1E2}})", v, &err));
  CHECK_EQ(v.dump(), std::string("{\"b\": 1, \"a\": [true, null, 2.5, \"xé😀\\n\\u0001\"], \"c\": {\"z\": 0, \"y\": 100.0}}"));
  CHECK(!json::parse("{\"a\": }", v, &err));
  CHECK(!json::parse("[1, 2", v, &err));

  // Value::as_int() safety on boundaries, overflow, NaN, Infinity
  CHECK_EQ(json::Value(LLONG_MAX).as_int(-7), LLONG_MAX);
  CHECK_EQ(json::Value(LLONG_MIN).as_int(-7), LLONG_MIN);
  CHECK_EQ(json::parse_or_null("9223372036854775807").as_int(-7), LLONG_MAX);
  CHECK_EQ(json::parse_or_null("-9223372036854775808").as_int(-7), LLONG_MIN);
  CHECK_EQ(json::parse_or_null("9223372036854775808").as_int(-7), -7LL);
  CHECK_EQ(json::parse_or_null("-9223372036854775809").as_int(-7), -7LL);
  CHECK_EQ(json::parse_or_null("999999999999999999999999999").as_int(-7), -7LL);
  CHECK_EQ(json::Value(1e30).as_int(-7), -7LL);
  CHECK_EQ(json::Value(-1e30).as_int(-7), -7LL);
  CHECK_EQ(json::Value(9223372036854775808.0).as_int(-7), -7LL);
  CHECK_EQ(json::Value(NAN).as_int(-7), -7LL);
  CHECK_EQ(json::Value(INFINITY).as_int(-7), -7LL);
  CHECK_EQ(json::Value(-INFINITY).as_int(-7), -7LL);
  CHECK_EQ(json::Value("123").as_int(-7), -7LL);

  // Value::try_as_int() strict integer extraction
  int32_t i32 = 0;
  CHECK(json::parse_or_null("42").try_as_int<int32_t>(i32, 0, 100) && i32 == 42);
  CHECK(json::parse_or_null("100.0").try_as_int<int32_t>(i32, 0, 100) && i32 == 100);
  CHECK(json::parse_or_null("1e2").try_as_int<int32_t>(i32, 0, 100) && i32 == 100);
  CHECK(!json::parse_or_null("1.5").try_as_int<int32_t>(i32, 0, 100));
  CHECK(!json::parse_or_null("-1").try_as_int<int32_t>(i32, 0, 100));
  CHECK(!json::parse_or_null("101").try_as_int<int32_t>(i32, 0, 100));
  CHECK(!json::parse_or_null("3000000000").try_as_int<int32_t>(i32));
  CHECK(!json::Value(NAN).try_as_int<int32_t>(i32));
  CHECK(!json::Value(INFINITY).try_as_int<int32_t>(i32));
  CHECK(!json::Value("42").try_as_int<int32_t>(i32));
  CHECK(!json::Value(true).try_as_int<int32_t>(i32));

  // Compact Value storage: <= 40 bytes on 64-bit platforms (32B on libc++, 40B on libstdc++)
  static_assert(sizeof(json::Value) <= 40, "ms::json::Value must stay compact (<= 40 bytes)");
  CHECK(sizeof(json::Value) <= 40);

  // Object key count boundaries (0, 1, 16, 17, 32) and duplicate keys before/at/after 16-key hybrid threshold
  {
    for (int n : {0, 1, 16, 17, 32}) {
      std::string s = "{";
      for (int i = 0; i < n; i++) {
        if (i) s += ",";
        s += "\"k" + std::to_string(i) + "\":" + std::to_string(i);
      }
      s += "}";
      json::Value obj;
      CHECK(json::parse(s, obj, &err));
      CHECK(obj.is_object());
      CHECK_EQ(obj.size(), (size_t)n);
      for (int i = 0; i < n; i++) {
        CHECK_EQ(obj.obj()[i].first, "k" + std::to_string(i));
        CHECK_EQ(obj.obj()[i].second.as_int(-1), (long long)i);
      }
    }

    // Duplicates before threshold (small object linear path): first-seen order preserved, last-wins
    {
      json::Value obj;
      CHECK(json::parse(R"({"a":1,"b":2,"c":3,"a":10,"c":30,"b":20,"a":100})", obj, &err));
      CHECK_EQ(obj.size(), (size_t)3);
      CHECK_EQ(obj.dump(), std::string(R"({"a": 100, "b": 20, "c": 30})"));
    }

    // Duplicates at the 16-key threshold (stays on linear path without allocating map)
    {
      std::string s = "{";
      for (int i = 0; i < 16; i++) {
        if (i) s += ",";
        s += "\"k" + std::to_string(i) + "\":" + std::to_string(i);
      }
      s += ",\"k0\":100,\"k8\":800,\"k15\":1500,\"k0\":1000}";
      json::Value obj;
      CHECK(json::parse(s, obj, &err));
      CHECK_EQ(obj.size(), (size_t)16);
      CHECK_EQ(obj.obj()[0].first, std::string("k0"));
      CHECK_EQ(obj.obj()[8].first, std::string("k8"));
      CHECK_EQ(obj.obj()[15].first, std::string("k15"));
      CHECK_EQ(obj["k0"].as_int(-1), 1000LL);
      CHECK_EQ(obj["k8"].as_int(-1), 800LL);
      CHECK_EQ(obj["k15"].as_int(-1), 1500LL);
      CHECK_EQ(obj["k7"].as_int(-1), 7LL);
    }

    // Duplicates before, across, and after the 16->17 promotion threshold
    {
      std::string s = "{";
      for (int i = 0; i < 16; i++) {
        if (i) s += ",";
        s += "\"k" + std::to_string(i) + "\":" + std::to_string(i);
      }
      // Duplicate before 17th unique key, then 17th..32nd unique keys, then duplicates of pre-, at-, and post-threshold keys
      s += ",\"k0\":100";
      for (int i = 16; i < 32; i++) {
        s += ",\"k" + std::to_string(i) + "\":" + std::to_string(i);
      }
      s += ",\"k0\":200,\"k15\":1500,\"k16\":1600,\"k31\":3100}";
      json::Value obj;
      CHECK(json::parse(s, obj, &err));
      CHECK_EQ(obj.size(), (size_t)32);
      for (int i = 0; i < 32; i++) {
        CHECK_EQ(obj.obj()[i].first, "k" + std::to_string(i));
      }
      CHECK_EQ(obj["k0"].as_int(-1), 200LL);
      CHECK_EQ(obj["k1"].as_int(-1), 1LL);
      CHECK_EQ(obj["k15"].as_int(-1), 1500LL);
      CHECK_EQ(obj["k16"].as_int(-1), 1600LL);
      CHECK_EQ(obj["k31"].as_int(-1), 3100LL);
    }
  }

  // Large object with duplicate keys: seeded hashing, O(N) parsing, insertion order preserved, last-wins
  {
    std::string big = "{";
    for (int i = 0; i < 10000; i++) {
      if (i) big += ",";
      big += "\"k" + std::to_string(i) + "\":" + std::to_string(i);
    }
    big += ",\"k0\":99999,\"k5000\":88888}";
    for (int round = 0; round < 3; round++) {
      json::Value obj;
      CHECK(json::parse(big, obj, &err));
      CHECK_EQ(obj.size(), (size_t)10000);
      CHECK_EQ(obj["k0"].as_int(), 99999LL);
      CHECK_EQ(obj["k5000"].as_int(), 88888LL);
      CHECK_EQ(obj["k9999"].as_int(), 9999LL);
      CHECK_EQ(obj.obj()[0].first, std::string("k0"));
      CHECK_EQ(obj.obj()[5000].first, std::string("k5000"));
    }
  }

  // Per-object key cap (max_object_keys): custom cap, duplicate key at cap, and default 16,384 cap
  {
    json::ParseOptions kopt;
    kopt.max_object_keys = 4;
    CHECK(json::parse(R"({"a":1,"b":2,"c":3,"d":4})", v, &err, kopt));
    CHECK_EQ(v.size(), (size_t)4);
    CHECK(json::parse(R"({"a":1,"b":2,"c":3,"d":4,"b":20})", v, &err, kopt));
    CHECK_EQ(v.size(), (size_t)4);
    CHECK_EQ(v["b"].as_int(), 20LL);
    CHECK_EQ(v.obj()[1].first, std::string("b"));
    CHECK(!json::parse(R"({"a":1,"b":2,"c":3,"d":4,"e":5})", v, &err, kopt));

    // Cap enforcement across the 16/17 hybrid promotion boundary (linear phase & promoted-map phase)
    for (size_t cap : {(size_t)16, (size_t)17, (size_t)20}) {
      json::ParseOptions bopt;
      bopt.max_object_keys = cap;
      std::string at_cap = "{";
      for (size_t i = 0; i < cap; i++) {
        if (i) at_cap += ',';
        at_cap += "\"k" + std::to_string(i) + "\":" + std::to_string(i);
      }
      std::string with_dup = at_cap + ",\"k0\":999,\"k" + std::to_string(cap - 1) + "\":888}";
      std::string over_cap = at_cap + ",\"overflow\":1}";
      at_cap += '}';
      CHECK(json::parse(at_cap, v, &err, bopt));
      CHECK_EQ(v.size(), cap);
      CHECK(json::parse(with_dup, v, &err, bopt));
      CHECK_EQ(v.size(), cap);
      CHECK_EQ(v["k0"].as_int(), 999LL);
      CHECK_EQ(v["k" + std::to_string(cap - 1)].as_int(), 888LL);
      CHECK_EQ(v.obj()[0].first, std::string("k0"));
      CHECK(!json::parse(over_cap, v, &err, bopt));
    }

    std::string ok_keys = "{";
    for (int i = 0; i < 16384; i++) {
      if (i) ok_keys += ',';
      ok_keys += "\"k" + std::to_string(i) + "\":0";
    }
    ok_keys += '}';
    CHECK(json::parse(ok_keys, v, &err));
    CHECK_EQ(v.size(), (size_t)16384);

    std::string too_many_keys = ok_keys;
    too_many_keys.pop_back();
    too_many_keys += ",\"k16384\":0}";
    CHECK(!json::parse(too_many_keys, v, &err));
  }

  // Nesting depth cap: 128 allowed, 129 rejected
  {
    std::string d128(128, '[');
    d128.append(128, ']');
    CHECK(json::parse(d128, v, &err));
    std::string d129(129, '[');
    d129.append(129, ']');
    CHECK(!json::parse(d129, v, &err));
  }

  // Node cap: default 300,000 supports >= 262,144 elements (200K-context token arrays) while rejecting max_nodes + 1
  {
    json::ParseOptions small_opt;
    small_opt.max_nodes = 5;
    CHECK(json::parse("[1,2,3,4]", v, &err, small_opt));      // 5 nodes
    CHECK(!json::parse("[1,2,3,4,5]", v, &err, small_opt));   // 6 nodes

    std::string arr;
    arr.reserve(262144 * 2 + 2);
    arr += '[';
    for (int i = 0; i < 262144; i++) {
      if (i) arr += ',';
      arr += '0';
    }
    arr += ']';  // 262,145 nodes (1 array + 262,144 elements)
    CHECK(json::parse(arr, v, &err));
    CHECK(v.is_array() && v.size() == 262144);

    std::string too_big;
    too_big.reserve(300000 * 2 + 2);
    too_big += '[';
    for (int i = 0; i < 300000; i++) {
      if (i) too_big += ',';
      too_big += '0';
    }
    too_big += ']';  // 300,001 nodes (exceeds default max_nodes = 300,000)
    CHECK(!json::parse(too_big, v, &err));
  }

  // Exact 64-bit integer storage, BigInt preservation, and UB-free as_int() bounds / non-finite handling
  {
    CHECK(json::parse("9223372036854775807", v, &err));
    CHECK_EQ(v.as_int(-1), LLONG_MAX);
    CHECK(json::parse("-9223372036854775808", v, &err));
    CHECK_EQ(v.as_int(-1), LLONG_MIN);
    CHECK(json::parse("9007199254740993", v, &err));  // 2^53 + 1 (not exact in double)
    CHECK_EQ(v.as_int(-1), 9007199254740993LL);
    CHECK(json::parse("9223372036854775808", v, &err));  // INT64_MAX + 1 -> BigInt, returns default
    CHECK(v.is_int());
    CHECK_EQ(v.as_int(-42), -42LL);
    CHECK_EQ(v.dump(), std::string("9223372036854775808"));
    uint64_t u64 = 0;
    CHECK(v.try_as_int<uint64_t>(u64) && u64 == 9223372036854775808ULL);
    CHECK(json::parse("999999999999999999999999999999", v, &err));
    CHECK_EQ(v.as_int(-42), -42LL);
    CHECK_EQ(v.dump(), std::string("999999999999999999999999999999"));
    CHECK_EQ(json::Value(9223372036854775808.0).as_int(-7), -7LL);   // 2^63 as double -> out of range
    CHECK_EQ(json::Value(-1e20).as_int(-7), -7LL);
    CHECK_EQ(json::Value(NAN).as_int(-7), -7LL);
    CHECK_EQ(json::Value(INFINITY).as_int(-7), -7LL);
    CHECK_EQ(json::Value(-INFINITY).as_int(-7), -7LL);
    CHECK_EQ(json::Value(42.9).as_int(-7), 42LL);
  }

  // Guarded Value::push_back() / set() and mismatched const/non-const accessors
  {
    json::Value s("hello");
    s.push_back(json::Value(1));
    CHECK(s.is_string());
    bool arr_threw = false;
    try { (void)s.arr(); } catch (const std::logic_error&) { arr_threw = true; }
    CHECK(arr_threw);
    bool obj_threw = false;
    try { (void)s.obj(); } catch (const std::logic_error&) { obj_threw = true; }
    CHECK(obj_threw);
    const json::Value& cs = s;
    CHECK(cs.arr().empty());
    CHECK(cs.obj().empty());
    const json::Value num(42);
    CHECK(num.str().empty());
    json::Value n;
    n.push_back(json::Value(1));
    CHECK(n.is_array() && n.size() == 1);
    n.arr().push_back(json::Value(2));
    CHECK(n.size() == 2 && n[1].as_int() == 2);
    json::Value o;
    o.set("k", json::Value("v"));
    CHECK(o.is_object() && o["k"].str() == "v");
    o.obj().emplace_back("k2", json::Value("v2"));
    CHECK(o.size() == 2 && o["k2"].str() == "v2");
  }

  // Strict RFC 8259 strings: reject unescaped control bytes (< 0x20) and lone surrogates
  {
    CHECK(!json::parse(std::string("\"a\x00""b\"", 5), v, &err));
    CHECK(!json::parse("\"a\x01""b\"", v, &err));
    CHECK(!json::parse("\"a\nb\"", v, &err));
    CHECK(!json::parse("\"a\tb\"", v, &err));
    CHECK(!json::parse("\"a\x1f""b\"", v, &err));
    CHECK(!json::parse("\"\\ud800\"", v, &err));
    CHECK(!json::parse("\"\\udc00\"", v, &err));
    CHECK(!json::parse("\"\\ud800\\u0041\"", v, &err));
    CHECK(!json::parse("\"\\ud800\\ud800\"", v, &err));
    CHECK(json::parse("\"\\ud83d\\ude00\"", v, &err));
    CHECK_EQ(v.str(), std::string("😀"));
  }

  // SWAR + lookup-table string scanning & dump_string span-copy edge cases
  {
    // 1. Plain strings across 8-byte word boundaries (lengths 0..33)
    for (size_t len = 0; len <= 33; ++len) {
      std::string raw(len, 'a');
      for (size_t i = 0; i < len; ++i) raw[i] = static_cast<char>(' ' + (i % 90));
      // avoid '"' and '\\' in plain test
      for (char& ch : raw) {
        if (ch == '"' || ch == '\\') ch = '_';
      }
      std::string quoted = "\"" + raw + "\"";
      CHECK(json::parse(quoted, v, &err));
      CHECK_EQ(v.str(), raw);
      CHECK_EQ(v.dump(), quoted);
    }

    // 2. Special bytes ('"', '\\', control chars) at every offset 0..16 within aligned/unaligned 8-byte words
    for (size_t pos = 0; pos <= 16; ++pos) {
      std::string prefix(pos, 'x');
      std::string suffix(17 - pos, 'y');

      // Quote escape and round-trip
      {
        std::string raw = prefix + "\"" + suffix;
        std::string dumped = json::Value(raw).dump();
        CHECK_EQ(dumped, "\"" + prefix + "\\\"" + suffix + "\"");
        CHECK(json::parse(dumped, v, &err));
        CHECK_EQ(v.str(), raw);
      }
      // Backslash escape and round-trip
      {
        std::string raw = prefix + "\\" + suffix;
        std::string dumped = json::Value(raw).dump();
        CHECK_EQ(dumped, "\"" + prefix + "\\\\" + suffix + "\"");
        CHECK(json::parse(dumped, v, &err));
        CHECK_EQ(v.str(), raw);
      }
      // Unescaped control byte rejected at exact byte offset (opening '"' is at offset 0, so control byte is at pos + 1)
      {
        std::string bad = "\"" + prefix + std::string(1, '\x07') + suffix + "\"";
        err.clear();
        CHECK(!json::parse(bad, v, &err));
        CHECK(err.find("at offset " + std::to_string(pos + 1)) != std::string::npos);
      }
    }

    // 3. Exhaustive control bytes 0x00..0x1F: rejected unescaped, escaped via hex/short table, round-trip clean
    for (int c = 0; c < 0x20; ++c) {
      std::string bad = std::string("\"0123456789") + static_cast<char>(c) + "abcdef\"";
      err.clear();
      CHECK(!json::parse(bad, v, &err));
      CHECK(err.find("at offset 11") != std::string::npos);

      std::string raw = std::string("prefix_01234567_") + static_cast<char>(c) + "_suffix_89abcdef";
      std::string dumped = json::Value(raw).dump();
      if (c == '\b') CHECK(dumped.find("\\b") != std::string::npos);
      else if (c == '\f') CHECK(dumped.find("\\f") != std::string::npos);
      else if (c == '\n') CHECK(dumped.find("\\n") != std::string::npos);
      else if (c == '\r') CHECK(dumped.find("\\r") != std::string::npos);
      else if (c == '\t') CHECK(dumped.find("\\t") != std::string::npos);
      else {
        char expected[8];
        snprintf(expected, sizeof(expected), "\\u%04x", c);
        CHECK(dumped.find(expected) != std::string::npos);
      }
      CHECK(json::parse(dumped, v, &err));
      CHECK_EQ(v.str(), raw);
    }

    // 4. Multi-byte UTF-8 (>= 0x80, including 0x80..0x9F and 0xA0..0xFF bytes) across 8-byte boundaries
    {
      const std::string utf8 =
          "é"            // C3 A9
          "€"            // E2 82 AC (contains 0x82 in 0x80..0x9F)
          "日本語テスト"  // 3-byte CJK
          "😀🚀𐍈"       // 4-byte supplementary plane (contains 0x80..0x9F and 0xF0)
          "ÿ"            // C3 BF (contains 0xBF)
          "ascii_tail_0123456789";
      for (size_t pad = 0; pad < 8; ++pad) {
        std::string s = std::string(pad, 'z') + utf8 + "\n" + utf8;
        std::string dumped = json::Value(s).dump();
        CHECK(json::parse(dumped, v, &err));
        CHECK_EQ(v.str(), s);
        CHECK_EQ(v.dump(), dumped);
      }
    }

    // 5. Lone surrogates after long SWAR-scanned prefix
    {
      std::string long_prefix(25, 'a');
      CHECK(!json::parse("\"" + long_prefix + "\\ud800\"", v, &err));
      CHECK(!json::parse("\"" + long_prefix + "\\udc00\"", v, &err));
      CHECK(!json::parse("\"" + long_prefix + "\\ud800\\u0041\"", v, &err));
      CHECK(json::parse("\"" + long_prefix + "\\ud83d\\ude00" + long_prefix + "\"", v, &err));
      CHECK_EQ(v.str(), long_prefix + "😀" + long_prefix);
    }

    // 6. dump_string on empty vs non-empty output buffers & empty/nested containers in Value::dump
    {
      std::string buf;
      json::dump_string(buf, "hello\tworld");
      CHECK_EQ(buf, std::string("\"hello\\tworld\""));
      buf += ", ";
      json::dump_string(buf, "second\n\"line\"\\end");
      CHECK_EQ(buf, std::string("\"hello\\tworld\", \"second\\n\\\"line\\\"\\\\end\""));

      CHECK_EQ(json::Value::array().dump(), std::string("[]"));
      CHECK_EQ(json::Value::object().dump(), std::string("{}"));
      std::string deep(128, '[');
      deep.append(128, ']');
      CHECK(json::parse(deep, v, &err));
      CHECK_EQ(v.dump(), deep);
    }
  }

  // Strict RFC 8259 numbers: reject leading zeros, trailing decimal, empty exponent, NaN/Infinity by default
  {
    CHECK(!json::parse("01", v, &err));
    CHECK(!json::parse("-01", v, &err));
    CHECK(!json::parse("00", v, &err));
    CHECK(!json::parse("1.", v, &err));
    CHECK(!json::parse("-0.", v, &err));
    CHECK(!json::parse("1e", v, &err));
    CHECK(!json::parse("1e+", v, &err));
    CHECK(!json::parse("1E-", v, &err));
    CHECK(!json::parse("NaN", v, &err));
    CHECK(!json::parse("Infinity", v, &err));
    CHECK(!json::parse("-Infinity", v, &err));
    CHECK(!json::parse("1e9999", v, &err));
    CHECK(json::parse("-0", v, &err));
    CHECK_EQ(v.dump(), std::string("0"));
    CHECK_EQ(v.as_int(-1), 0LL);

    // Non-finite opt-in via ParseOptions
    json::ParseOptions nf_opt;
    nf_opt.allow_non_finite = true;
    CHECK(json::parse("NaN", v, &err, nf_opt) && std::isnan(v.as_double()));
    CHECK(json::parse("Infinity", v, &err, nf_opt) && std::isinf(v.as_double()) && v.as_double() > 0);
    CHECK(json::parse("-Infinity", v, &err, nf_opt) && std::isinf(v.as_double()) && v.as_double() < 0);
  }
}

// ---------------------------------------------------------------------------------------------------------------
static void test_tokenizer_oracle(const tok::Tokenizer& tk) {
  // tests/data/tok/<name> + <name>.ids were produced by Homebrew llama-tokenize (tools/tok_oracle_check.py)
  std::string dir = data_dir() + "/tok";
  DIR* d = opendir(dir.c_str());
  CHECK(d != nullptr);
  if (!d) return;
  int files = 0;
  while (dirent* e = readdir(d)) {
    std::string n = e->d_name;
    if (n.size() < 5 || n.substr(n.size() - 4) != ".ids") continue;
    std::string text, ids_s;
    std::string base = n.substr(0, n.size() - 4);
    CHECK(slurp(dir + "/" + base, text) && slurp(dir + "/" + n, ids_s));
    std::vector<int32_t> want;
    std::istringstream is(ids_s);
    for (int32_t x; is >> x;) want.push_back(x);
    std::vector<int32_t> got = tk.encode(text);
    bool ok = got == want;
    if (!ok) {
      size_t i = 0;
      while (i < got.size() && i < want.size() && got[i] == want[i]) i++;
      fprintf(stderr, "  %s: mismatch at token %zu (got %zu want %zu tokens)\n", base.c_str(), i, got.size(),
              want.size());
    }
    CHECK(ok);
    // round trip (exact for valid UTF-8 input)
    if (valid_utf8(text)) CHECK(tk.decode(got) == text);
    files++;
  }
  closedir(d);
  CHECK(files >= 10);
  fprintf(stderr, "  oracle files checked: %d\n", files);
}

static void test_tokenizer_basics(const tok::Tokenizer& tk) {
  CHECK_EQ(tk.n_vocab(), 129280);
  CHECK_EQ(tk.bos(), 0);
  CHECK_EQ(tk.eos(), 1);
  CHECK_EQ(tk.find_token("<｜User｜>"), 128803);
  CHECK_EQ(tk.find_token("<think>"), 128821);
  CHECK_EQ(tk.find_token("｜DSML｜"), 128825);
  CHECK(tk.encode("").empty());
  CHECK_EQ(tk.encode("x", true, true).front(), 0);
  // control tokens need parse_special; user-defined (<think>) are always matched (llama.cpp semantics)
  auto a = tk.encode("<｜User｜><think>", false);
  CHECK(a.size() > 2 && a.back() == 128821);
  auto b = tk.encode("<｜User｜><think>", true);
  CHECK(b.size() == 2 && b[0] == 128803 && b[1] == 128821);
  // pre-tokenizer pieces
  auto p = tk.pretokenize("Hello world!! 12345 你好abc\n\n  x");
  std::vector<std::string> want = {"Hello", " world", "!!", " ", "123", "45", " ", "你好", "abc", "\n\n", " ", " x"};
  CHECK(p == want);
  // control tokens render only with special=true
  CHECK(tk.piece(1, true) == "<｜end▁of▁sentence｜>");
  CHECK(tk.piece(1, false).empty());
  CHECK(tk.piece(128821, false) == "<think>");  // user-defined: always rendered
  // invalid UTF-8 -> U+FFFD tokens, never crashes
  auto inv = tk.encode(std::string("a\xff\xc3", 3));
  CHECK(tk.decode(inv) == "a\xEF\xBF\xBD\xEF\xBF\xBD");
}

static void test_stream_decoder(const tok::Tokenizer& tk) {
  std::string text = "naïve 😀👨‍👩‍👧 中文テキスト ≠ €100 \xF0\x9F\x87\xBA\xF0\x9F\x87\xB8 done";
  auto ids = tk.encode(text);
  tok::StreamDecoder dec(tk);
  std::string acc;
  for (int32_t id : ids) {
    std::string s = dec.push(id);
    CHECK(valid_utf8(s));
    acc += s;
  }
  acc += dec.flush();
  CHECK(acc == text);
  // byte tokens of "€" (E2 82 AC) one at a time: nothing is released until the sequence is complete
  uint32_t b2u[256];
  for (int x = 0, n = 0; x < 256; x++) {
    bool direct = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
    b2u[x] = direct ? (uint32_t)x : (uint32_t)(256 + n++);
  }
  std::vector<int32_t> bytes;
  for (unsigned char c : std::string("\xE2\x82\xAC")) {
    uint32_t cp = b2u[c];
    std::string s;
    if (cp < 0x80) s += (char)cp;
    else { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
    bytes.push_back(tk.find_token(s));
  }
  CHECK(bytes[0] >= 0 && bytes[1] >= 0 && bytes[2] >= 0);
  tok::StreamDecoder d2(tk);
  CHECK(d2.push(bytes[0]).empty());
  CHECK(d2.push(bytes[1]).empty());
  CHECK_EQ(d2.pending(), (size_t)2);
  CHECK(d2.push(bytes[2]) == "€");
  // truncated tail flushes as U+FFFD
  d2.push(bytes[0]);
  CHECK(d2.flush() == "\xEF\xBF\xBD");
  // invalid continuation -> replacement immediately, the following ASCII passes through
  CHECK(d2.push_bytes("\xE2" "A") == "\xEF\xBF\xBD" "A");
}

static void test_speed(const tok::Tokenizer& tk) {
  std::string text;
  if (!slurp(data_dir() + "/tok/code_python.txt", text)) return;
  std::string big;
  while (big.size() < (4u << 20)) big += text;
  Timer t;
  auto ids = tk.encode(big);
  double ms = t.ms();
  double mbps = big.size() / ms / 1e3;
  fprintf(stderr, "  speed: %.1f MB in %.1f ms = %.1f MB/s (%zu tokens)\n", big.size() / 1e6, ms, mbps, ids.size());
  CHECK(mbps >= 5.0);
}

// ---------------------------------------------------------------------------------------------------------------
static void test_chat_vectors() {
  // DeepSeek reference vectors (encoding/tests on the HF repo); encode_case(case, "chat") semantics
  for (int n = 1; n <= 5; n++) {
    std::string in, want;
    std::string base = data_dir() + "/chat/test_";
    CHECK(slurp(base + "input_" + std::to_string(n) + ".json", in));
    CHECK(slurp(base + "output_" + std::to_string(n) + ".txt", want));
    json::Value body;
    CHECK(json::parse(in, body));
    if (body.is_array()) {
      json::Value b = json::Value::object();
      b.set("messages", body);
      body = b;
    }
    if (!body.has("thinking_mode")) body.set("thinking_mode", json::Value("chat"));
    std::string out, err;
    bool ok = chat::format_request(body, out, &err);
    CHECK(ok);
    if (out != want) fprintf(stderr, "  chat vector %d differs: %s\n", n, err.c_str());
    CHECK(out == want);
  }
}

static void test_chat_leading_system_turns() {
  const std::string kEffort =
      "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

  // 1. Single-system prompt in thinking and chat modes (add_generation_prompt true and false)
  {
    json::Value msgs;
    CHECK(json::parse(R"([{"role":"system","content":"You are concise."}])", msgs));
    std::string out;

    // thinking mode, add_generation_prompt=true (default)
    chat::Options o;
    CHECK(chat::format(msgs, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>" + kEffort + "You are concise.<｜Assistant｜><think>");

    // thinking mode, add_generation_prompt=false
    o.add_generation_prompt = false;
    CHECK(chat::format(msgs, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>" + kEffort + "You are concise.");

    // chat mode, add_generation_prompt=true
    o = chat::Options();
    o.thinking_mode = "chat";
    CHECK(chat::format(msgs, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>You are concise.<｜Assistant｜></think>");

    // chat mode, add_generation_prompt=false
    o.add_generation_prompt = false;
    CHECK(chat::format(msgs, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>You are concise.");
  }

  // 2. system + assistant histories (with and without wo_eos and drop_thinking, thinking and chat modes)
  {
    json::Value msgs_eos;
    CHECK(json::parse(
        R"([{"role":"system","content":"sys"},{"role":"assistant","reasoning_content":"r0","content":"a0"}])",
        msgs_eos));
    json::Value msgs_wo_eos;
    CHECK(json::parse(
        R"([{"role":"system","content":"sys"},{"role":"assistant","reasoning_content":"r0","content":"a0","wo_eos":true}])",
        msgs_wo_eos));
    std::string out;

    // thinking mode, drop_thinking=true (leading system is last user-like turn -> keep assistant reasoning)
    chat::Options o;
    o.add_generation_prompt = false;
    CHECK(chat::format(msgs_eos, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>" + kEffort +
                     "sys<｜Assistant｜><think>r0</think>a0<｜end▁of▁sentence｜>");

    CHECK(chat::format(msgs_wo_eos, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>" + kEffort + "sys<｜Assistant｜><think>r0</think>a0");

    // thinking mode, drop_thinking=false
    o.drop_thinking = false;
    CHECK(chat::format(msgs_eos, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>" + kEffort +
                     "sys<｜Assistant｜><think>r0</think>a0<｜end▁of▁sentence｜>");

    CHECK(chat::format(msgs_wo_eos, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>" + kEffort + "sys<｜Assistant｜><think>r0</think>a0");

    // chat mode
    o = chat::Options();
    o.thinking_mode = "chat";
    o.add_generation_prompt = false;
    CHECK(chat::format(msgs_eos, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>sys<｜Assistant｜></think>a0<｜end▁of▁sentence｜>");

    CHECK(chat::format(msgs_wo_eos, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>sys<｜Assistant｜></think>a0");
  }

  // 3. system + assistant + user histories (drop_thinking true vs false)
  {
    json::Value msgs;
    CHECK(json::parse(
        R"([{"role":"system","content":"sys"},{"role":"assistant","reasoning_content":"r0","content":"a0"},{"role":"user","content":"u1"}])",
        msgs));
    std::string out;

    // drop_thinking=true: earlier assistant reasoning dropped and system transition uses </think>
    chat::Options o;
    CHECK(chat::format(msgs, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>" + kEffort +
                     "sys<｜Assistant｜></think>a0<｜end▁of▁sentence｜><｜User｜>u1<｜Assistant｜><think>");

    // drop_thinking=false: earlier assistant reasoning preserved and system transition uses <think>
    o.drop_thinking = false;
    CHECK(chat::format(msgs, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>" + kEffort +
                     "sys<｜Assistant｜><think>r0</think>a0<｜end▁of▁sentence｜><｜User｜>u1<｜Assistant｜><think>");
  }

  // 4. Leading system followed by latest_reminder or another system message stays silent at index 0
  {
    json::Value msgs_rem;
    CHECK(json::parse(
        R"([{"role":"system","content":"sys"},{"role":"latest_reminder","content":"rem"},{"role":"user","content":"u"}])",
        msgs_rem));
    chat::Options o;
    o.thinking_mode = "chat";
    std::string out;
    CHECK(chat::format(msgs_rem, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>sys<｜latest_reminder｜>rem<｜User｜>u<｜Assistant｜></think>");

    json::Value msgs_multi_sys;
    CHECK(json::parse(R"([{"role":"system","content":"s0"},{"role":"system","content":"s1"}])", msgs_multi_sys));
    CHECK(chat::format(msgs_multi_sys, json::Value(), json::Value(), o, out));
    CHECK(out == "<｜begin▁of▁sentence｜><｜System｜>s0<｜System｜>s1<｜Assistant｜></think>");
  }
}

static void test_chat_misc() {
  json::Value msgs;
  json::parse(R"([{"role":"user","content":"hi"},{"role":"assistant","content":"yo","reasoning_content":"r1"},
                  {"role":"user","content":"again"}])",
              msgs);
  chat::Options o;
  std::string out;
  CHECK(chat::format(msgs, json::Value(), json::Value(), o, out));
  CHECK(out ==
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough "
        "the reasoning)\n\n<｜User｜>hi<｜Assistant｜></think>yo<｜end▁of▁sentence｜><｜User｜>again<｜Assistant｜><think>");
  o.drop_thinking = false;
  o.reasoning_effort = json::Value("medium");
  CHECK(chat::format(msgs, json::Value(), json::Value(), o, out));
  CHECK(out.find("Reasoning Effort: 75") != std::string::npos);
  CHECK(out.find("<｜Assistant｜><think>r1</think>yo") != std::string::npos);
  // 1214 effort aliases: minimal=50, xhigh=75, none turns thinking off when thinking_mode is omitted
  o.reasoning_effort = json::Value("minimal");
  CHECK(chat::format(msgs, json::Value(), json::Value(), o, out) && out.find("Reasoning Effort: 50") != std::string::npos);
  o.reasoning_effort = json::Value("xhigh");
  CHECK(chat::format(msgs, json::Value(), json::Value(), o, out) && out.find("Reasoning Effort: 75") != std::string::npos);
  {
    json::Value rq = json::Value::object();
    rq.set("messages", msgs);
    rq.set("reasoning_effort", json::Value("none"));
    chat::Options res;
    std::string rout;
    CHECK(chat::format_request(rq, rout, nullptr, &res) && res.thinking_mode == "chat");
    CHECK(rout.find("Reasoning Effort:") == std::string::npos);
  }
  o = chat::Options();
  o.thinking_mode = "chat";
  o.add_generation_prompt = false;
  CHECK(chat::format(msgs, json::Value(), json::Value(), o, out));
  CHECK(out == "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>yo<｜end▁of▁sentence｜><｜User｜>again");
  o.reasoning_effort = json::Value(0);
  std::string err;
  CHECK(!chat::format(msgs, json::Value(), json::Value(), o, out, &err) && !err.empty());

  // reply parsing: round trip of a rendered tool call
  std::string reply =
      "plan it</think>Let me check.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter "
      "name=\"location\" string=\"true\">Beijing</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" "
      "string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
  chat::Reply r = chat::parse_reply(reply, true);
  CHECK(r.reasoning == "plan it");
  CHECK(r.content == "Let me check.");
  CHECK(r.tool_calls.size() == 1);
  CHECK(r.tool_calls[0]["function"]["name"].str() == "get_weather");
  CHECK(r.tool_calls[0]["function"]["arguments"].str() == "{\"location\": \"Beijing\", \"days\": 3}");
  chat::Reply r2 = chat::parse_reply("half a thought", true);
  CHECK(r2.reasoning == "half a thought" && r2.content.empty());
  chat::Reply r3 = chat::parse_reply("plain answer<｜end▁of▁sentence｜>", false);
  CHECK(r3.content == "plain answer" && r3.tool_calls.size() == 0);

  // Adversarial chat formatting tests: non-array fields and non-object elements
  {
    auto check_bad_req = [&](const std::string& js) {
      json::Value req;
      CHECK(json::parse(js, req));
      std::string rout, rerr;
      CHECK(!chat::format_request(req, rout, &rerr) && !rerr.empty());
    };
    check_bad_req(R"({"messages":[{"role":"user","content":"hi"}],"tools":"bad"})");
    check_bad_req(R"({"messages":[{"role":"system","content":"s","tools":{"a":1}}]})");
    check_bad_req(R"({"messages":[{"role":"system","content":"s","tools":[123]}]})");
    check_bad_req(R"({"messages":[{"role":"assistant","content":"","tool_calls":"bad"}]})");
    check_bad_req(R"({"messages":[{"role":"assistant","content":"","tool_calls":[123]}]})");
    check_bad_req(R"({"messages":[{"role":"user","content_blocks":"bad"}]})");
    check_bad_req(R"({"messages":[{"role":"user","content_blocks":[123]}]})");
    check_bad_req(R"({"messages":[{"role":"user","content":[123]}]})");
    check_bad_req(R"({"messages":[{"role":"tool","content_blocks":"bad"}]})");

    // Empty messages array must be rejected (alone, with tools, response_format, and add_bos=false)
    check_bad_req(R"({"messages":[]})");
    check_bad_req(R"({"messages":[],"tools":[{"type":"function","function":{"name":"f","parameters":{}}}]})");
    check_bad_req(R"({"messages":[],"response_format":{"type":"json_object"}})");
    {
      json::Value empty_msgs = json::Value::array();
      json::Value tools_arr;
      CHECK(json::parse(R"([{"type":"function","function":{"name":"f","parameters":{}}}])", tools_arr));
      json::Value rf_obj;
      CHECK(json::parse(R"({"type":"json_object"})", rf_obj));
      chat::Options opt_bos;
      chat::Options opt_nobos;
      opt_nobos.add_bos = false;
      std::string rout, rerr;
      CHECK(!chat::format(empty_msgs, json::Value(), json::Value(), opt_bos, rout, &rerr) && !rerr.empty());
      rerr.clear();
      CHECK(!chat::format(empty_msgs, json::Value(), json::Value(), opt_nobos, rout, &rerr) && !rerr.empty());
      rerr.clear();
      CHECK(!chat::format(empty_msgs, tools_arr, json::Value(), opt_bos, rout, &rerr) && !rerr.empty());
      rerr.clear();
      CHECK(!chat::format(empty_msgs, json::Value(), rf_obj, opt_bos, rout, &rerr) && !rerr.empty());
    }
  }

  // Adversarial chat formatting tests: nested tool_result depth cap (> 32 rejected)
  {
    auto make_nested = [](int depth) {
      json::Value inner = json::Value::array();
      json::Value tb = json::Value::object();
      tb.set("type", json::Value("text"));
      tb.set("text", json::Value("leaf"));
      inner.push_back(std::move(tb));
      for (int i = 0; i < depth; i++) {
        json::Value tr = json::Value::object();
        tr.set("type", json::Value("tool_result"));
        tr.set("content", std::move(inner));
        json::Value arr = json::Value::array();
        arr.push_back(std::move(tr));
        inner = std::move(arr);
      }
      json::Value msg = json::Value::object();
      msg.set("role", json::Value("user"));
      msg.set("content_blocks", std::move(inner));
      json::Value msgs2 = json::Value::array();
      msgs2.push_back(std::move(msg));
      json::Value req = json::Value::object();
      req.set("messages", std::move(msgs2));
      return req;
    };
    std::string rout, rerr;
    CHECK(chat::format_request(make_nested(5), rout, &rerr));
    CHECK(!chat::format_request(make_nested(35), rout, &rerr) && !rerr.empty());
  }

  // Adversarial chat formatting tests: <｜deepseek_image｜> bypass vectors rejected, legitimate image blocks preserved
  {
    auto check_img_rej = [&](const std::string& js) {
      json::Value req;
      CHECK(json::parse(js, req));
      std::string rout, rerr;
      CHECK(!chat::format_request(req, rout, &rerr) && !rerr.empty());
    };
    // tool_result string content
    check_img_rej(R"({"messages":[{"role":"user","content_blocks":[{"type":"tool_result","content":"<｜deepseek_image｜>"}]}]})");
    // unknown block type string
    check_img_rej(R"({"messages":[{"role":"user","content_blocks":[{"type":"foo<｜deepseek_image｜>"}]}]})");
    // non-string content (object)
    check_img_rej(R"({"messages":[{"role":"user","content":{"a":"<｜deepseek_image｜>"}}]})");
    // top-level tools
    check_img_rej(R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","description":"<｜deepseek_image｜>"}}]})");
    // top-level response_format
    check_img_rej(R"({"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"<｜deepseek_image｜>"}})");
    // assistant tool_calls (raw and double-encoded JSON unicode escape \uff5c)
    check_img_rej(R"({"messages":[{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"{\"x\":\"<｜deepseek_image｜>\"}"}}]}]})");
    check_img_rej(R"({"messages":[{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"{\"x\":\"<\\uff5cdeepseek_image\\uff5c>\"}"}}]}]})");
    // non-string reasoning_content
    check_img_rej(R"({"messages":[{"role":"assistant","content":"ok","reasoning_content":{"x":"<｜deepseek_image｜>"}}]})");

    // Legitimate image / image_url blocks still emit <｜deepseek_image｜> and populate images_out
    json::Value ok_req;
    CHECK(json::parse(
        R"({"messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]})",
        ok_req));
    std::string rout, rerr;
    std::vector<json::Value> imgs;
    CHECK(chat::format_request(ok_req, rout, &rerr, nullptr, &imgs));
    CHECK_EQ(imgs.size(), (size_t)1);
    CHECK(rout.find("<｜deepseek_image｜>") != std::string::npos);
  }

  // Adversarial DSML reply parsing: malformed string="false" parameters rejected
  {
    std::string bad_inject =
        "ok\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" "
        "string=\"false\">1, \"evil\": true</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    chat::Reply rb = chat::parse_reply(bad_inject, false);
    CHECK_EQ(rb.tool_calls.size(), (size_t)0);
    CHECK(rb.content == bad_inject);

    std::string bad_nan =
        "ok\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" "
        "string=\"false\">NaN</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    chat::Reply rnan = chat::parse_reply(bad_nan, false);
    CHECK_EQ(rnan.tool_calls.size(), (size_t)0);

    std::string good_obj =
        "ok\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"obj\" "
        "string=\"false\">{\"x\":1,\"y\":[true,null]}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    chat::Reply rg = chat::parse_reply(good_obj, false);
    CHECK_EQ(rg.tool_calls.size(), (size_t)1);
    CHECK_EQ(rg.tool_calls[0]["function"]["arguments"].str(),
             std::string("{\"obj\": {\"x\": 1, \"y\": [true, null]}}"));
  }

  // Tool result sorting correctness: out-of-order, non-tool_result position preservation,
  // duplicate tool_calls IDs (last-wins), unmatched tool_use_id fallback (key 0, stable),
  // and assistant with empty/missing tool_calls preserving previous order map.
  {
    // 1. Out-of-order tool_results with interleaved text blocks preserved in place
    json::Value req;
    CHECK(json::parse(
        R"({"messages":[
          {"role":"assistant","content":"","tool_calls":[
            {"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}},
            {"id":"c2","type":"function","function":{"name":"f","arguments":"{}"}},
            {"id":"c3","type":"function","function":{"name":"f","arguments":"{}"}}
          ]},
          {"role":"user","content_blocks":[
            {"type":"text","text":"PREFIX"},
            {"type":"tool_result","tool_use_id":"c3","content":"RES_3"},
            {"type":"text","text":"MIDDLE"},
            {"type":"tool_result","tool_use_id":"c1","content":"RES_1"},
            {"type":"tool_result","tool_use_id":"c2","content":"RES_2"},
            {"type":"text","text":"SUFFIX"}
          ]}
        ]})",
        req));
    std::string rout, rerr;
    CHECK(chat::format_request(req, rout, &rerr));
    size_t p_pre = rout.find("PREFIX");
    size_t p_r1 = rout.find("RES_1");
    size_t p_mid = rout.find("MIDDLE");
    size_t p_r2 = rout.find("RES_2");
    size_t p_r3 = rout.find("RES_3");
    size_t p_suf = rout.find("SUFFIX");
    CHECK(p_pre != std::string::npos && p_r1 != std::string::npos && p_mid != std::string::npos &&
          p_r2 != std::string::npos && p_r3 != std::string::npos && p_suf != std::string::npos);
    CHECK(p_pre < p_r1 && p_r1 < p_mid && p_mid < p_r2 && p_r2 < p_r3 && p_r3 < p_suf);

    // 2. Duplicate tool_calls IDs: last-wins (matches encoding.py dict semantics)
    // tool_calls: [dup (0), mid (1), dup (2)] -> order["dup"] = 2, order["mid"] = 1
    // Results [dup, mid] should sort to [mid (1), dup (2)].
    CHECK(json::parse(
        R"({"messages":[
          {"role":"assistant","content":"","tool_calls":[
            {"id":"dup","type":"function","function":{"name":"f","arguments":"{}"}},
            {"id":"mid","type":"function","function":{"name":"f","arguments":"{}"}},
            {"id":"dup","type":"function","function":{"name":"f","arguments":"{}"}}
          ]},
          {"role":"tool","tool_call_id":"dup","content":"DUP_RES"},
          {"role":"tool","tool_call_id":"mid","content":"MID_RES"}
        ]})",
        req));
    CHECK(chat::format_request(req, rout, &rerr));
    size_t p_mid_res = rout.find("MID_RES");
    size_t p_dup_res = rout.find("DUP_RES");
    CHECK(p_mid_res != std::string::npos && p_dup_res != std::string::npos && p_mid_res < p_dup_res);

    // 3. Unmatched tool_use_id fallback to key 0 with stable relative ordering
    // tool_calls: [c0 (0), c1 (1), c2 (2)]
    // Results: [c2 (2), unkA (0), c0 (0), unkB (0), c1 (1)]
    // Stable sort by key -> [unkA (0), c0 (0), unkB (0), c1 (1), c2 (2)]
    CHECK(json::parse(
        R"({"messages":[
          {"role":"assistant","content":"","tool_calls":[
            {"id":"c0","type":"function","function":{"name":"f","arguments":"{}"}},
            {"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}},
            {"id":"c2","type":"function","function":{"name":"f","arguments":"{}"}}
          ]},
          {"role":"tool","tool_call_id":"c2","content":"RES_C2"},
          {"role":"tool","tool_call_id":"unkA","content":"RES_UNKA"},
          {"role":"tool","tool_call_id":"c0","content":"RES_C0"},
          {"role":"tool","tool_call_id":"unkB","content":"RES_UNKB"},
          {"role":"tool","tool_call_id":"c1","content":"RES_C1"}
        ]})",
        req));
    CHECK(chat::format_request(req, rout, &rerr));
    size_t p_ua = rout.find("RES_UNKA");
    size_t p_c0 = rout.find("RES_C0");
    size_t p_ub = rout.find("RES_UNKB");
    size_t p_c1 = rout.find("RES_C1");
    size_t p_c2 = rout.find("RES_C2");
    CHECK(p_ua != std::string::npos && p_c0 != std::string::npos && p_ub != std::string::npos &&
          p_c1 != std::string::npos && p_c2 != std::string::npos);
    CHECK(p_ua < p_c0 && p_c0 < p_ub && p_ub < p_c1 && p_c1 < p_c2);

    // 4. Intermediate assistant message with empty/missing tool_calls leaves prior order intact
    CHECK(json::parse(
        R"({"messages":[
          {"role":"assistant","content":"","tool_calls":[
            {"id":"a1","type":"function","function":{"name":"f","arguments":"{}"}},
            {"id":"a2","type":"function","function":{"name":"f","arguments":"{}"}}
          ]},
          {"role":"assistant","content":"thinking","tool_calls":[]},
          {"role":"tool","tool_call_id":"a2","content":"RES_A2"},
          {"role":"tool","tool_call_id":"a1","content":"RES_A1"}
        ]})",
        req));
    CHECK(chat::format_request(req, rout, &rerr));
    size_t p_a1 = rout.find("RES_A1");
    size_t p_a2 = rout.find("RES_A2");
    CHECK(p_a1 != std::string::npos && p_a2 != std::string::npos && p_a1 < p_a2);

    // 5. Large adversarial tool_calls and reversed tool_results (O(M + K log K), not O(K log K * M))
    {
      constexpr int kN = 10000;
      json::Value tcs = json::Value::array();
      tcs.arr().reserve(kN);
      for (int i = 0; i < kN; i++) {
        json::Value fn = json::Value::object();
        fn.set("name", json::Value("f"));
        fn.set("arguments", json::Value("{}"));
        json::Value tc = json::Value::object();
        tc.set("id", json::Value("id_" + std::to_string(i)));
        tc.set("type", json::Value("function"));
        tc.set("function", std::move(fn));
        tcs.push_back(std::move(tc));
      }
      json::Value asst = json::Value::object();
      asst.set("role", json::Value("assistant"));
      asst.set("content", json::Value(""));
      asst.set("tool_calls", std::move(tcs));

      json::Value msgs_arr = json::Value::array();
      msgs_arr.arr().reserve(kN + 1);
      msgs_arr.push_back(std::move(asst));
      for (int i = kN - 1; i >= 0; i--) {
        json::Value tm = json::Value::object();
        tm.set("role", json::Value("tool"));
        tm.set("tool_call_id", json::Value("id_" + std::to_string(i)));
        tm.set("content", json::Value("R_" + std::to_string(i) + "_E"));
        msgs_arr.push_back(std::move(tm));
      }
      json::Value big_req = json::Value::object();
      big_req.set("messages", std::move(msgs_arr));

      Timer timer;
      CHECK(chat::format_request(big_req, rout, &rerr));
      double ms_elapsed = timer.ms();
      // Verify first, middle, and last tool results are sorted in ascending order
      size_t p_first = rout.find("R_0_E");
      size_t p_mid2 = rout.find("R_5000_E");
      size_t p_last = rout.find("R_9999_E");
      CHECK(p_first != std::string::npos && p_mid2 != std::string::npos && p_last != std::string::npos);
      CHECK(p_first < p_mid2 && p_mid2 < p_last);
      CHECK(ms_elapsed < 5000.0);
    }

    // 6. Merging many tool messages into a user message with many extra keys (O(T + U), not O(T * U))
    {
      constexpr int kKeys = 5000;
      constexpr int kTools = 5000;
      json::Value u = json::Value::object();
      u.set("role", json::Value("user"));
      u.set("content", json::Value("BASE_USER"));
      for (int i = 0; i < kKeys; i++) u.set("k" + std::to_string(i), json::Value(i));

      json::Value msgs_arr = json::Value::array();
      msgs_arr.arr().reserve(kTools + 1);
      msgs_arr.push_back(std::move(u));
      for (int i = 0; i < kTools; i++) {
        json::Value tm = json::Value::object();
        tm.set("role", json::Value("tool"));
        tm.set("tool_call_id", json::Value("t" + std::to_string(i)));
        tm.set("content", json::Value("TM_" + std::to_string(i) + "_Z"));
        msgs_arr.push_back(std::move(tm));
      }
      json::Value merge_req = json::Value::object();
      merge_req.set("messages", std::move(msgs_arr));

      Timer timer;
      CHECK(chat::format_request(merge_req, rout, &rerr));
      double ms_elapsed = timer.ms();
      size_t p_u = rout.find("BASE_USER");
      size_t p_t0 = rout.find("TM_0_Z");
      size_t p_tlast = rout.find("TM_4999_Z");
      CHECK(p_u != std::string::npos && p_t0 != std::string::npos && p_tlast != std::string::npos);
      CHECK(p_u < p_t0 && p_t0 < p_tlast);
      // All tool messages merged into the single user turn (only one <｜User｜> header)
      size_t first_user_hdr = rout.find("<｜User｜>");
      CHECK(first_user_hdr != std::string::npos);
      CHECK(rout.find("<｜User｜>", first_user_hdr + 1) == std::string::npos);
      CHECK(ms_elapsed < 5000.0);
    }

    // 7. User message with task prevents subsequent user merge, but allows tool merge
    {
      CHECK(json::parse(
          R"({"messages":[
            {"role":"user","content":"TASK_U","task":"my_task"},
            {"role":"tool","tool_call_id":"x","content":"TOOL_MERGED"},
            {"role":"user","content":"NEXT_U"}
          ]})",
          req));
      CHECK(chat::format_request(req, rout, &rerr));
      size_t u1 = rout.find("<｜User｜>");
      size_t u2 = rout.find("<｜User｜>", u1 + 1);
      CHECK(u1 != std::string::npos && u2 != std::string::npos);
      size_t p_tm = rout.find("TOOL_MERGED");
      size_t p_nu = rout.find("NEXT_U");
      CHECK(p_tm != std::string::npos && p_nu != std::string::npos);
      CHECK(u1 < p_tm && p_tm < u2 && u2 < p_nu);
    }
  }
}

static void test_chat_move_and_alloc() {
  auto imgs_equal = [](const std::vector<json::Value>& a, const std::vector<json::Value>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++)
      if (a[i].dump() != b[i].dump()) return false;
    return true;
  };

  // 1. DeepSeek reference vectors: const Value& vs Value&& byte-identical output and images_out
  for (int n = 1; n <= 5; n++) {
    std::string in, want;
    std::string base = data_dir() + "/chat/test_";
    CHECK(slurp(base + "input_" + std::to_string(n) + ".json", in));
    CHECK(slurp(base + "output_" + std::to_string(n) + ".txt", want));
    json::Value body;
    CHECK(json::parse(in, body));
    if (body.is_array()) {
      json::Value b = json::Value::object();
      b.set("messages", std::move(body));
      body = std::move(b);
    }
    if (!body.has("thinking_mode")) body.set("thinking_mode", json::Value("chat"));
    const std::string before_dump = body.dump();

    std::string out_const, out_move, err_const, err_move;
    std::vector<json::Value> imgs_const, imgs_move;
    CHECK(chat::format_request(body, out_const, &err_const, nullptr, &imgs_const));
    // Verify const overload did not mutate input
    CHECK(body.dump() == before_dump);
    CHECK(chat::format_request(std::move(body), out_move, &err_move, nullptr, &imgs_move));
    CHECK(out_const == want);
    CHECK(out_move == out_const);
    CHECK(imgs_equal(imgs_const, imgs_move));
  }

  // 2. Multimodal image & image_url blocks (including nested inside tool_result)
  {
    const std::string js =
        R"({"thinking_mode":"chat","messages":[)"
        R"({"role":"user","content":[{"type":"text","text":"first"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]},)"
        R"({"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},)"
        R"({"role":"tool","tool_call_id":"c1","content":[{"type":"text","text":"res"},{"type":"image","data":"BBBB"}]},)"
        R"({"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,CCCC"}},{"type":"text","text":"end"}]}]})";
    json::Value req1, req2;
    CHECK(json::parse(js, req1));
    CHECK(json::parse(js, req2));
    std::string o1, o2, e1, e2;
    std::vector<json::Value> i1, i2;
    CHECK(chat::format_request(req1, o1, &e1, nullptr, &i1));
    CHECK(chat::format_request(std::move(req2), o2, &e2, nullptr, &i2));
    CHECK(o1 == o2);
    CHECK_EQ(i1.size(), (size_t)3);
    CHECK(imgs_equal(i1, i2));
  }

  // 3. Reversed tool_result ordering, duplicate assistant tool_calls IDs (last-duplicate-wins), and unknown IDs
  {
    const std::string js =
        R"({"thinking_mode":"chat","messages":[)"
        R"({"role":"assistant","content":"","tool_calls":[)"
        R"({"id":"dup","type":"function","function":{"name":"f0","arguments":"{}"}},)"
        R"({"id":"mid","type":"function","function":{"name":"f1","arguments":"{}"}},)"
        R"({"id":"dup","type":"function","function":{"name":"f2","arguments":"{}"}}]},)"
        R"({"role":"tool","tool_call_id":"dup","content":"from_dup"},)"
        R"({"role":"tool","tool_call_id":"unk1","content":"from_unk1"},)"
        R"({"role":"tool","tool_call_id":"mid","content":"from_mid"},)"
        R"({"role":"tool","tool_call_id":"unk2","content":"from_unk2"}]})";
    json::Value req1, req2;
    CHECK(json::parse(js, req1));
    CHECK(json::parse(js, req2));
    std::string o1, o2, e1, e2;
    CHECK(chat::format_request(req1, o1, &e1));
    CHECK(chat::format_request(std::move(req2), o2, &e2));
    CHECK(o1 == o2);
    // unk1 (0), unk2 (0, stable), mid (1), dup (2, last-duplicate-wins)
    size_t p_unk1 = o2.find("<tool_result>from_unk1</tool_result>");
    size_t p_unk2 = o2.find("<tool_result>from_unk2</tool_result>");
    size_t p_mid = o2.find("<tool_result>from_mid</tool_result>");
    size_t p_dup = o2.find("<tool_result>from_dup</tool_result>");
    CHECK(p_unk1 != std::string::npos && p_unk2 != std::string::npos &&
          p_mid != std::string::npos && p_dup != std::string::npos);
    CHECK(p_unk1 < p_unk2 && p_unk2 < p_mid && p_mid < p_dup);
  }

  // 4. drop_thinking turns: erases prior reasoning_content/thinking and compacts unknown roles before last_user
  {
    const std::string js =
        R"({"thinking_mode":"thinking","drop_thinking":true,"messages":[)"
        R"({"role":"user","content":"u1"},)"
        R"({"role":"assistant","content":"a1","reasoning_content":"r1"},)"
        R"({"role":"assistant","content":"a2","thinking":"t2"},)"
        R"({"role":"user","content":"u2"},)"
        R"({"role":"assistant","content":"a3","reasoning_content":"r3"}]})";
    json::Value req1, req2;
    CHECK(json::parse(js, req1));
    CHECK(json::parse(js, req2));
    std::string o1, o2, e1, e2;
    CHECK(chat::format_request(req1, o1, &e1));
    CHECK(chat::format_request(std::move(req2), o2, &e2));
    CHECK(o1 == o2);
    CHECK(o2.find("r1") == std::string::npos);
    CHECK(o2.find("t2") == std::string::npos);
    CHECK(o2.find("r3") != std::string::npos);
  }

  // 5. <｜deepseek_image｜> injection vectors (including object-key injection and double-encoded \uff5c) on both overloads
  {
    const char* bad_cases[] = {
        R"({"messages":[{"role":"user","content":"<｜deepseek_image｜>"}]})",
        R"({"messages":[{"role":"user","content":{"<｜deepseek_image｜>":"v"}}]})",
        R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"<｜deepseek_image｜>":"x","name":"f"}}]})",
        R"({"messages":[{"role":"user","content":"hi"}],"response_format":{"<｜deepseek_image｜>":1}})",
        R"({"messages":[{"role":"assistant","content":"ok","reasoning_content":{"<｜deepseek_image｜>":1}}]})",
        R"({"messages":[{"role":"user","content_blocks":[{"type":"tool_result","content":"<｜deepseek_image｜>"}]}]})",
        R"({"messages":[{"role":"user","content_blocks":[{"type":"bad<｜deepseek_image｜>"}]}]})",
        R"({"messages":[{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"{\"x\":\"<\\uff5cdeepseek_image\\uff5c>\"}"}}]}]})",
    };
    for (const char* js : bad_cases) {
      json::Value r1, r2;
      CHECK(json::parse(js, r1));
      CHECK(json::parse(js, r2));
      std::string o1, o2, e1, e2;
      CHECK(!chat::format_request(r1, o1, &e1) && !e1.empty());
      CHECK(!chat::format_request(std::move(r2), o2, &e2) && !e2.empty());
      CHECK(e1 == e2);
    }
  }

  // 6. Direct chat::format(Value&&, Value&&, Value&&, ...) vs const overload parity
  {
    json::Value m1, t1, rf1;
    CHECK(json::parse(R"([{"role":"user","content":"hello"}])", m1));
    CHECK(json::parse(R"([{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}])", t1));
    CHECK(json::parse(R"({"type":"json_object"})", rf1));
    json::Value m2 = m1, t2 = t1, rf2 = rf1;
    chat::Options opt;
    std::string o1, o2, e1, e2;
    CHECK(chat::format(m1, t1, rf1, opt, o1, &e1));
    CHECK(chat::format(std::move(m2), std::move(t2), std::move(rf2), opt, o2, &e2));
    CHECK(o1 == o2);
  }

  // 7. Allocation regression test: multi-megabyte image_url request via Value&& allocates < 1 MiB
  {
    const size_t kImgBytes = 4u << 20;  // 4 MiB base64 payload
    std::string payload(kImgBytes, 'A');
    json::Value img_url = json::Value::object();
    img_url.set("url", json::Value("data:image/png;base64," + payload));
    json::Value img_block = json::Value::object();
    img_block.set("type", json::Value("image_url"));
    img_block.set("image_url", std::move(img_url));
    json::Value txt_block = json::Value::object();
    txt_block.set("type", json::Value("text"));
    txt_block.set("text", json::Value("describe this image"));
    json::Value content = json::Value::array();
    content.push_back(std::move(txt_block));
    content.push_back(std::move(img_block));
    json::Value msg = json::Value::object();
    msg.set("role", json::Value("user"));
    msg.set("content", std::move(content));
    json::Value msgs = json::Value::array();
    msgs.push_back(std::move(msg));
    json::Value body = json::Value::object();
    body.set("messages", std::move(msgs));

    std::string out, err;
    std::vector<json::Value> imgs_out;
    g_alloc_bytes = 0;
    g_track_allocs = true;
    bool ok = chat::format_request(std::move(body), out, &err, nullptr, &imgs_out);
    g_track_allocs = false;
    const size_t alloc_bytes = static_cast<size_t>(g_alloc_bytes);
    CHECK(ok);
    CHECK_EQ(imgs_out.size(), (size_t)1);
    CHECK(imgs_out[0]["image_url"]["url"].str().size() > kImgBytes);
    CHECK(out.find("<｜deepseek_image｜>") != std::string::npos);
    if (alloc_bytes >= (1u << 20)) {
      fprintf(stderr, "  unexpectedly large allocation during move format_request: %zu bytes\n", alloc_bytes);
    }
    CHECK(alloc_bytes < (1u << 20));
  }
}

static void test_chat_image_and_sort_hardening() {
  auto count_img_tokens = [](std::string_view s) {
    const std::string_view tok = "<｜deepseek_image｜>";
    size_t count = 0, pos = 0;
    while ((pos = s.find(tok, pos)) != std::string_view::npos) {
      count++;
      pos += tok.size();
    }
    return count;
  };

  auto check_reject_both = [&](const std::string& js) {
    json::Value r1, r2;
    CHECK(json::parse(js, r1));
    CHECK(json::parse(js, r2));
    std::string o1 = "stale_out_1", o2 = "stale_out_2", e1, e2;
    std::vector<json::Value> i1 = {json::Value("stale_img_1")};
    std::vector<json::Value> i2 = {json::Value("stale_img_2")};
    CHECK(!chat::format_request(r1, o1, &e1, nullptr, &i1));
    CHECK(!chat::format_request(std::move(r2), o2, &e2, nullptr, &i2));
    CHECK(!e1.empty() && e1 == e2);
    CHECK(o1.empty() && o2.empty());
    CHECK(i1.empty() && i2.empty());
    // Also check images_out == nullptr overload clears out on failure
    json::Value r3;
    CHECK(json::parse(js, r3));
    std::string o3 = "stale_out_3", e3;
    CHECK(!chat::format_request(r3, o3, &e3, nullptr, nullptr));
    CHECK(!e3.empty() && o3.empty());
  };

  // 1. Array content with <｜deepseek_image｜> alongside empty or non-empty content_blocks across all roles
  const char* all_roles[] = {"user", "system", "assistant", "tool", "latest_reminder"};
  for (const char* role : all_roles) {
    const std::string r(role);
    // Both content (array with token) and empty content_blocks
    check_reject_both(R"({"messages":[{"role":")" + r +
                      R"(","content":["<｜deepseek_image｜>"],"content_blocks":[]}]})");
    // Both content (array with token) and non-empty content_blocks
    check_reject_both(R"({"messages":[{"role":")" + r +
                      R"(","content":[{"type":"text","text":"<｜deepseek_image｜>"}],"content_blocks":[{"type":"text","text":"ok"}]}]})");
    // Both benign content and content_blocks (ambiguous dual fields rejected)
    check_reject_both(R"({"messages":[{"role":")" + r +
                      R"(","content":"ok","content_blocks":[]}]})");
    check_reject_both(R"({"messages":[{"role":")" + r +
                      R"(","content":"ok","content_blocks":[{"type":"text","text":"ok"}]}]})");
  }

  // Non-user array content with <｜deepseek_image｜> (without content_blocks)
  for (const char* role : {"system", "assistant", "tool", "latest_reminder"}) {
    const std::string r(role);
    check_reject_both(R"({"messages":[{"role":")" + r + R"(","content":["<｜deepseek_image｜>"]}]})");
    check_reject_both(R"({"messages":[{"role":")" + r +
                      R"(","content":[{"type":"text","text":"<｜deepseek_image｜>"}]}]})");
  }

  // User array content with <｜deepseek_image｜> alongside null content_blocks
  check_reject_both(
      R"({"messages":[{"role":"user","content":["<｜deepseek_image｜>"],"content_blocks":null}]})");
  check_reject_both(
      R"({"messages":[{"role":"user","content":[{"type":"text","text":"<｜deepseek_image｜>"}],"content_blocks":null}]})");

  // User empty array content / empty content_blocks succeeds cleanly without stale content
  for (const char* js : {
           R"({"thinking_mode":"chat","messages":[{"role":"user","content":[]}]})",
           R"({"thinking_mode":"chat","messages":[{"role":"user","content_blocks":[]}]})",
       }) {
    json::Value r1, r2;
    CHECK(json::parse(js, r1));
    CHECK(json::parse(js, r2));
    std::string o1, o2, e1, e2;
    std::vector<json::Value> i1, i2;
    CHECK(chat::format_request(r1, o1, &e1, nullptr, &i1));
    CHECK(chat::format_request(std::move(r2), o2, &e2, nullptr, &i2));
    CHECK(o1 == o2);
    CHECK(i1.empty() && i2.empty());
    CHECK_EQ(count_img_tokens(o1), (size_t)0);
  }

  // 2. Nested tool_result images (depth >= 2): no ghost images extracted, 0 placeholders rendered
  {
    const char* nested_cases[] = {
        R"({"thinking_mode":"chat","messages":[{"role":"user","content_blocks":[)"
        R"({"type":"tool_result","content":[{"type":"tool_result","content":[)"
        R"({"type":"image","data":"GHOST1"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}]}]})",
        R"({"thinking_mode":"chat","messages":[{"role":"tool","tool_call_id":"c1","content":[)"
        R"({"type":"tool_result","content":[{"type":"image","data":"GHOST2"}]}]}]})",
    };
    for (const char* js : nested_cases) {
      json::Value r1, r2;
      CHECK(json::parse(js, r1));
      CHECK(json::parse(js, r2));
      std::string o1, o2, e1, e2;
      std::vector<json::Value> i1, i2;
      CHECK(chat::format_request(r1, o1, &e1, nullptr, &i1));
      CHECK(chat::format_request(std::move(r2), o2, &e2, nullptr, &i2));
      CHECK(o1 == o2);
      CHECK(i1.empty() && i2.empty());
      CHECK_EQ(count_img_tokens(o1), (size_t)0);
      CHECK(o1.find("[Unsupported tool_result]") != std::string::npos);
    }

    // Token injection inside nested tool_result is still rejected
    check_reject_both(
        R"({"messages":[{"role":"user","content_blocks":[{"type":"tool_result","content":[{"type":"tool_result","content":[{"type":"text","text":"<｜deepseek_image｜>"}]}]}]}]})");
    check_reject_both(
        R"({"messages":[{"role":"user","content_blocks":[{"type":"tool_result","content":[{"type":"tool_result","content":[{"type":"image","data":"<｜deepseek_image｜>"}]}]}]}]})");
  }

  // 3. Non-user content_blocks with images or <｜deepseek_image｜> rejected
  for (const char* role : {"system", "assistant", "latest_reminder"}) {
    const std::string r(role);
    check_reject_both(R"({"messages":[{"role":")" + r +
                      R"(","content_blocks":[{"type":"image","data":"AAAA"}]}]})");
    check_reject_both(R"({"messages":[{"role":")" + r +
                      R"(","content_blocks":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]})");
    check_reject_both(R"({"messages":[{"role":")" + r +
                      R"(","content_blocks":[{"type":"tool_result","content":[{"type":"image","data":"AAAA"}]}]}]})");
    check_reject_both(R"({"messages":[{"role":")" + r +
                      R"(","content_blocks":[{"type":"text","text":"<｜deepseek_image｜>"}]}]})");
  }

  // 4. Unknown roles (including before last_user with drop_thinking=true) rejected early
  check_reject_both(
      R"({"thinking_mode":"thinking","drop_thinking":true,"messages":[)"
      R"({"role":"ghost","content_blocks":[{"type":"image","data":"AAAA"}]},)"
      R"({"role":"user","content":"hi"}]})");
  check_reject_both(
      R"({"thinking_mode":"thinking","drop_thinking":true,"messages":[)"
      R"({"role":"direct_search_results","content":"x"},)"
      R"({"role":"user","content":"hi"}]})");
  check_reject_both(
      R"({"thinking_mode":"thinking","drop_thinking":true,"messages":[)"
      R"({"content":"missing_role"},{"role":"user","content":"hi"}]})");

  // 5. Placeholder-count parity with both images_out == nullptr and images_out != nullptr
  {
    const std::string js =
        R"({"thinking_mode":"chat","messages":[{"role":"user","content":[)"
        R"({"type":"text","text":"one"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},)"
        R"({"type":"text","text":"two"},{"type":"image","data":"BBBB"}]}]})";
    json::Value r1, r2;
    CHECK(json::parse(js, r1));
    CHECK(json::parse(js, r2));
    std::string o_with, o_null, e1, e2;
    std::vector<json::Value> imgs;
    CHECK(chat::format_request(r1, o_with, &e1, nullptr, &imgs));
    CHECK(chat::format_request(std::move(r2), o_null, &e2, nullptr, nullptr));
    CHECK(o_with == o_null);
    CHECK_EQ(imgs.size(), (size_t)2);
    CHECK_EQ(count_img_tokens(o_with), (size_t)2);
  }

  // 6. Seeded sort_tool_results produces identical deterministic ordering across repeated calls
  {
    const std::string js =
        R"({"thinking_mode":"chat","messages":[)"
        R"({"role":"assistant","content":"","tool_calls":[)"
        R"({"id":"k_dup","type":"function","function":{"name":"f","arguments":"{}"}},)"
        R"({"id":"k_a","type":"function","function":{"name":"f","arguments":"{}"}},)"
        R"({"id":42,"type":"function","function":{"name":"f","arguments":"{}"}},)"
        R"({"id":"k_b","type":"function","function":{"name":"f","arguments":"{}"}},)"
        R"({"id":"k_dup","type":"function","function":{"name":"f","arguments":"{}"}}]},)"
        R"({"role":"tool","tool_call_id":"k_dup","content":"R_DUP"},)"
        R"({"role":"tool","tool_call_id":"k_unk1","content":"R_UNK1"},)"
        R"({"role":"tool","tool_call_id":"k_b","content":"R_B"},)"
        R"({"role":"tool","tool_call_id":42,"content":"R_42"},)"
        R"({"role":"tool","tool_call_id":"k_unk2","content":"R_UNK2"},)"
        R"({"role":"tool","tool_call_id":"k_a","content":"R_A"}]})";
    std::string first_out;
    for (int round = 0; round < 5; round++) {
      json::Value req;
      CHECK(json::parse(js, req));
      std::string out, err;
      CHECK(chat::format_request(std::move(req), out, &err));
      if (round == 0) first_out = out;
      else CHECK(out == first_out);
      size_t p_u1 = out.find("R_UNK1");
      size_t p_u2 = out.find("R_UNK2");
      size_t p_a = out.find("R_A");
      size_t p_42 = out.find("R_42");
      size_t p_b = out.find("R_B");
      size_t p_dup = out.find("R_DUP");
      CHECK(p_u1 != std::string::npos && p_u2 != std::string::npos && p_a != std::string::npos &&
            p_42 != std::string::npos && p_b != std::string::npos && p_dup != std::string::npos);
      CHECK(p_u1 < p_u2 && p_u2 < p_a && p_a < p_42 && p_42 < p_b && p_b < p_dup);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// tiny HTTP client
struct Resp {
  int status = 0;
  std::string headers, body;
};
static int connect_to(int port) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (connect(fd, (sockaddr*)&a, sizeof a) != 0) { close(fd); return -1; }
  return fd;
}
static bool read_resp(int fd, std::string& buf, Resp& r) {
  auto fill = [&]() {
    char tmp[8192];
    ssize_t k = recv(fd, tmp, sizeof tmp, 0);
    if (k <= 0) return false;
    buf.append(tmp, (size_t)k);
    return true;
  };
  size_t he;
  while ((he = buf.find("\r\n\r\n")) == std::string::npos)
    if (!fill()) return false;
  r.headers = buf.substr(0, he);
  r.status = atoi(r.headers.c_str() + 9);
  buf.erase(0, he + 4);
  std::string lh = r.headers;
  for (char& c : lh) c = (char)tolower((unsigned char)c);
  if (lh.find("transfer-encoding: chunked") != std::string::npos) {
    r.body.clear();
    while (true) {
      size_t le;
      while ((le = buf.find("\r\n")) == std::string::npos)
        if (!fill()) return false;
      size_t n = strtoul(buf.c_str(), nullptr, 16);
      while (buf.size() < le + 2 + n + 2)
        if (!fill()) return false;
      r.body += buf.substr(le + 2, n);
      buf.erase(0, le + 2 + n + 2);
      if (n == 0) return true;
    }
  }
  size_t cl = 0;
  size_t p = lh.find("content-length:");
  if (p != std::string::npos) cl = strtoul(lh.c_str() + p + 15, nullptr, 10);
  while (buf.size() < cl)
    if (!fill()) return false;
  r.body = buf.substr(0, cl);
  buf.erase(0, cl);
  return true;
}
static Resp http_hdr(int port, const std::string& method, const std::string& path,
                     const std::vector<std::pair<std::string, std::string>>& hdrs, const std::string& body = "") {
  Resp r;
  int fd = connect_to(port);
  if (fd < 0) return r;
  std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\n";
  for (const auto& [k, v] : hdrs) req += k + ": " + v + "\r\n";
  req += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  server::send_all(fd, req.data(), req.size());
  std::string buf;
  read_resp(fd, buf, r);
  close(fd);
  return r;
}
static Resp http(int port, const std::string& method, const std::string& path, const std::string& body = "") {
  return http_hdr(port, method, path, {}, body);
}
// parse SSE body into json events
static std::vector<json::Value> sse_events(const std::string& body, bool* done) {
  std::vector<json::Value> ev;
  *done = false;
  size_t p = 0;
  while ((p = body.find("data: ", p)) != std::string::npos) {
    size_t e = body.find("\n\n", p);
    std::string d = body.substr(p + 6, e - p - 6);
    if (d == "[DONE]") *done = true;
    else ev.push_back(json::parse_or_null(d));
    p = e;
  }
  return ev;
}

static void test_server(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  int port = srv.port();
  CHECK(port > 0);

  Resp m = http(port, "GET", "/v1/models");
  CHECK_EQ(m.status, 200);
  CHECK(json::parse_or_null(m.body)["data"][0]["id"].str() == "macseek-echo");
  CHECK_EQ(http(port, "GET", "/nope").status, 404);
  CHECK_EQ(http(port, "POST", "/v1/chat/completions", "{bad json").status, 400);
  CHECK_EQ(http(port, "POST", "/v1/chat/completions", R"({"messages":[{"role":"wizard","content":"x"}]})").status, 400);

  // /props and /v1/props with default EchoBackend (vision disabled, spec_k = 0)
  for (const char* ppath : {"/props", "/v1/props"}) {
    Resp pr = http(port, "GET", ppath);
    CHECK_EQ(pr.status, 200);
    json::Value pj = json::parse_or_null(pr.body);
    CHECK(pj["model"].str() == "macseek-echo");
    CHECK_EQ(pj["n_ctx"].as_int(), 0);
    CHECK_EQ(pj["default_max_tokens"].as_int(), (long long)cfg.default_max_tokens);
    CHECK_EQ(pj["max_body_bytes"].as_int(), (long long)cfg.max_body_bytes);
    CHECK(pj["supported_params"].is_array() && pj["supported_params"].size() > 0);
    CHECK(pj["modalities"]["vision"].is_bool() && !pj["modalities"]["vision"].as_bool());
    CHECK(pj["vision_loaded"].is_bool() && !pj["vision_loaded"].as_bool());
    CHECK(!pj.has("vision_limits"));
    CHECK(pj["speculation"]["enabled"].is_bool() && !pj["speculation"]["enabled"].as_bool());
    CHECK_EQ(pj["speculation"]["spec_k"].as_int(), 0);
  }

  // /props and /v1/props with a vision + speculation enabled stub backend
  {
    class CapStubBackend : public server::EchoBackend {
     public:
      using server::EchoBackend::EchoBackend;
      int max_context() const override { return 204800; }
      server::BackendCapabilities capabilities() const override {
        server::BackendCapabilities c;
        c.vision_loaded = true;
        c.spec_k = 8;
        c.max_images_per_request = 16;
        c.max_image_edge = 16384;
        c.max_image_pixels = 36000000ull;
        c.max_request_pixels = 72000000ull;
        c.max_image_bytes = 32ull << 20;
        return c;
      }
    };
    CapStubBackend vbe(tk, "deepseek-v4.1-flash");
    server::ServerConfig vcfg;
    vcfg.port = 0;
    vcfg.default_max_tokens = 2048;
    vcfg.max_body_bytes = 128u << 20;
    server::Server vsrv(tk, vbe, vcfg);
    CHECK(vsrv.start(&err));
    int vport = vsrv.port();
    CHECK(vport > 0);
    for (const char* ppath : {"/props", "/v1/props"}) {
      Resp pr = http(vport, "GET", ppath);
      CHECK_EQ(pr.status, 200);
      json::Value pj = json::parse_or_null(pr.body);
      CHECK(pj["model"].str() == "deepseek-v4.1-flash");
      CHECK_EQ(pj["n_ctx"].as_int(), 204800);
      CHECK_EQ(pj["default_max_tokens"].as_int(), 2048);
      CHECK_EQ(pj["max_body_bytes"].as_int(), (long long)(128u << 20));
      CHECK(pj["supported_params"].is_array() && pj["supported_params"].size() > 0);
      CHECK(pj["modalities"]["vision"].is_bool() && pj["modalities"]["vision"].as_bool());
      CHECK(pj["vision_loaded"].is_bool() && pj["vision_loaded"].as_bool());
      CHECK(pj["vision_limits"].is_object());
      CHECK_EQ(pj["vision_limits"]["max_images_per_request"].as_int(), 16);
      CHECK_EQ(pj["vision_limits"]["max_image_edge"].as_int(), 16384);
      CHECK_EQ(pj["vision_limits"]["max_image_pixels"].as_int(), 36000000ll);
      CHECK_EQ(pj["vision_limits"]["max_request_pixels"].as_int(), 72000000ll);
      CHECK_EQ(pj["vision_limits"]["max_image_bytes"].as_int(), (long long)(32ull << 20));
      CHECK(pj["speculation"]["enabled"].is_bool() && pj["speculation"]["enabled"].as_bool());
      CHECK_EQ(pj["speculation"]["spec_k"].as_int(), 8);
    }
    vsrv.stop();
  }

  const std::string text = "Héllo 世界 😀 echo test";
  json::Value rq = json::Value::object();
  json::Value msgs = json::Value::array();
  json::Value um = json::Value::object();
  um.set("role", json::Value("user"));
  um.set("content", json::Value(text));
  msgs.push_back(um);
  rq.set("messages", msgs);
  rq.set("thinking_mode", json::Value("chat"));

  // non-stream chat
  Resp c = http(port, "POST", "/v1/chat/completions", rq.dump());
  CHECK_EQ(c.status, 200);
  json::Value cj = json::parse_or_null(c.body);
  CHECK(cj["object"].str() == "chat.completion");
  CHECK(cj["choices"][0]["message"]["content"].str() == text);
  CHECK(cj["choices"][0]["finish_reason"].str() == "stop");
  CHECK(cj["usage"]["completion_tokens"].as_int() > 0);

  // thinking mode: echo emits </think> first -> empty reasoning, content = text
  rq.set("thinking_mode", json::Value("thinking"));
  json::Value tj = json::parse_or_null(http(port, "POST", "/v1/chat/completions", rq.dump()).body);
  CHECK(tj["choices"][0]["message"]["content"].str() == text);
  CHECK(tj["choices"][0]["message"]["reasoning_content"].is_string());

  // stream chat
  rq.set("stream", json::Value(true));
  Resp s = http(port, "POST", "/v1/chat/completions", rq.dump());
  CHECK_EQ(s.status, 200);
  CHECK(s.headers.find("text/event-stream") != std::string::npos);
  bool done;
  auto ev = sse_events(s.body, &done);
  CHECK(done);
  std::string content, reasoning, fin;
  int n_content_deltas = 0;
  for (auto& e : ev) {
    const json::Value& d = e["choices"][0]["delta"];
    content += d["content"].as_string();
    n_content_deltas += !d["content"].as_string().empty();
    reasoning += d["reasoning_content"].as_string();
    if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
  }
  CHECK(content == text);
  CHECK(n_content_deltas >= 4);  // streamed incrementally, not in one final chunk
  CHECK(reasoning.empty());
  CHECK(fin == "stop");

  // stop string + max_tokens
  rq.set("stream", json::Value(false));
  rq.set("thinking_mode", json::Value("chat"));
  rq.set("stop", json::Value("世"));
  json::Value st = json::parse_or_null(http(port, "POST", "/v1/chat/completions", rq.dump()).body);
  CHECK(st["choices"][0]["message"]["content"].str() == "Héllo ");
  CHECK(st["choices"][0]["finish_reason"].str() == "stop");
  rq.erase("stop");
  rq.set("max_tokens", json::Value(2));
  json::Value ml = json::parse_or_null(http(port, "POST", "/v1/chat/completions", rq.dump()).body);
  CHECK(ml["choices"][0]["finish_reason"].str() == "length");
  CHECK(ml["usage"]["completion_tokens"].as_int() == 2);
  // stream with stop string: hold-back must never leak a prefix of the stop string
  rq.erase("max_tokens");
  rq.set("stream", json::Value(true));
  rq.set("stop", json::Value("echo"));
  ev = sse_events(http(port, "POST", "/v1/chat/completions", rq.dump()).body, &done);
  content.clear();
  for (auto& e : ev) content += e["choices"][0]["delta"]["content"].as_string();
  CHECK(content == "Héllo 世界 😀 ");

  // /v1/completions (echo backend has no <｜User｜> in a raw prompt -> echoes from the start)
  json::Value cr = json::Value::object();
  cr.set("prompt", json::Value("raw prompt text"));
  json::Value cc = json::parse_or_null(http(port, "POST", "/v1/completions", cr.dump()).body);
  CHECK(cc["object"].str() == "text_completion");
  CHECK(cc["choices"][0]["text"].str() == "raw prompt text");
  cr.set("stream", json::Value(true));
  ev = sse_events(http(port, "POST", "/v1/completions", cr.dump()).body, &done);
  std::string ctext;
  for (auto& e : ev) ctext += e["choices"][0]["text"].as_string();
  CHECK(done && ctext == "raw prompt text");

  // n parameter validation on both /v1/chat/completions and /v1/completions
  {
    json::Value chat_base = json::Value::object();
    chat_base.set("messages", msgs);
    chat_base.set("thinking_mode", json::Value("chat"));
    json::Value comp_base = json::Value::object();
    comp_base.set("prompt", json::Value("raw prompt text"));

    for (const char* path : {"/v1/chat/completions", "/v1/completions"}) {
      const json::Value& base = (std::string(path) == "/v1/chat/completions") ? chat_base : comp_base;

      // omitted n, n: null, n: 1 -> HTTP 200
      CHECK_EQ(http(port, "POST", path, base.dump()).status, 200);
      {
        json::Value r = base;
        r.set("n", json::Value());
        CHECK_EQ(http(port, "POST", path, r.dump()).status, 200);
      }
      {
        json::Value r = base;
        r.set("n", json::Value(1));
        CHECK_EQ(http(port, "POST", path, r.dump()).status, 200);
      }

      // invalid n values -> HTTP 400 invalid_request_error
      std::vector<json::Value> bad_ns;
      bad_ns.push_back(json::Value(0));
      bad_ns.push_back(json::Value(-1));
      bad_ns.push_back(json::Value(2));
      bad_ns.push_back(json::Value(1.5));
      bad_ns.push_back(json::Value("two"));
      bad_ns.push_back(json::Value(true));
      for (const json::Value& bn : bad_ns) {
        json::Value r = base;
        r.set("n", bn);
        Resp resp = http(port, "POST", path, r.dump());
        CHECK_EQ(resp.status, 400);
        json::Value err_j = json::parse_or_null(resp.body);
        CHECK(err_j["error"]["type"].str() == "invalid_request_error");
      }
    }
  }

  // keep-alive: two requests on one connection
  int fd = connect_to(port);
  std::string req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\nGET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
  server::send_all(fd, req.data(), req.size());
  std::string buf;
  Resp k1, k2;
  CHECK(read_resp(fd, buf, k1) && k1.status == 200 && k1.body.find("ok") != std::string::npos);
  CHECK(read_resp(fd, buf, k2) && k2.status == 200 && k2.body.find("macseek-echo") != std::string::npos);
  close(fd);

  srv.stop();

  // pre-stream context limit rejection: HTTP 400 JSON before any SSE headers are sent
  struct LimitedEchoBackend : server::EchoBackend {
    int limit;
    LimitedEchoBackend(const tok::Tokenizer& t, int lim) : EchoBackend(t), limit(lim) {}
    int max_context() const override { return limit; }
  };
  LimitedEchoBackend lbe(tk, 16);
  server::ServerConfig lcfg;
  lcfg.port = 0;
  server::Server lsrv(tk, lbe, lcfg);
  CHECK(lsrv.start(&err));
  int lport = lsrv.port();
  CHECK(lport > 0);
  {
    json::Value ov = json::Value::object();
    json::Value omsgs = json::Value::array();
    json::Value oum = json::Value::object();
    oum.set("role", json::Value("user"));
    oum.set("content", json::Value("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen"));
    omsgs.push_back(oum);
    ov.set("messages", omsgs);
    ov.set("thinking_mode", json::Value("chat"));
    ov.set("stream", json::Value(true));
    Resp orsp = http(lport, "POST", "/v1/chat/completions", ov.dump());
    CHECK_EQ(orsp.status, 400);
    CHECK(orsp.headers.find("text/event-stream") == std::string::npos);
    CHECK(orsp.headers.find("application/json") != std::string::npos);
    json::Value oj = json::parse_or_null(orsp.body);
    std::string omsg = oj["error"]["message"].as_string();
    CHECK(omsg.find("exceeds maximum context length") != std::string::npos);
    CHECK(omsg.find("16") != std::string::npos);

    // non-stream overflow also returns HTTP 400 JSON
    ov.set("stream", json::Value(false));
    Resp orsp2 = http(lport, "POST", "/v1/chat/completions", ov.dump());
    CHECK_EQ(orsp2.status, 400);
    CHECK(json::parse_or_null(orsp2.body)["error"]["message"].as_string().find("exceeds maximum context length") != std::string::npos);

    // short prompt within limit still streams HTTP 200
    json::Value okq = json::Value::object();
    json::Value okmsgs = json::Value::array();
    json::Value okum = json::Value::object();
    okum.set("role", json::Value("user"));
    okum.set("content", json::Value("hi"));
    okmsgs.push_back(okum);
    okq.set("messages", okmsgs);
    okq.set("thinking_mode", json::Value("chat"));
    okq.set("stream", json::Value(true));
    Resp okr = http(lport, "POST", "/v1/chat/completions", okq.dump());
    CHECK_EQ(okr.status, 200);
    CHECK(okr.headers.find("text/event-stream") != std::string::npos);
  }
  lsrv.stop();
}

static std::unique_ptr<tok::Tokenizer> make_test_tokenizer() {
  tok::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "deepseek-v3";
  vd.bos = 0;
  vd.eos = 1;
  auto add = [&](const std::string& s, int32_t t) {
    vd.tokens.push_back(s);
    vd.types.push_back(t);
  };
  add("<｜begin▁of▁sentence｜>", tok::kTokControl);
  add("<｜end▁of▁sentence｜>", tok::kTokControl);
  add("<｜User｜>", tok::kTokControl);
  add("<｜Assistant｜>", tok::kTokControl);
  add("<think>", tok::kTokUserDefined);
  add("</think>", tok::kTokUserDefined);
  // 256 GPT-2 byte tokens
  for (int b = 0, n = 0; b < 256; b++) {
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + n++);
    std::string s;
    if (cp < 0x80) {
      s += (char)cp;
    } else {
      s += (char)(0xC0 | (cp >> 6));
      s += (char)(0x80 | (cp & 63));
    }
    add(s, tok::kTokNormal);
  }
  auto tk = std::make_unique<tok::Tokenizer>();
  std::string err;
  CHECK(tk->init(std::move(vd), &err));
  return tk;
}

static std::string lower_str(std::string s) {
  for (char& c : s) c = (char)tolower((unsigned char)c);
  return s;
}

static void test_server_hardening() {
  // 1. Constant-time comparison
  CHECK(server::constant_time_equals("secret-key", "secret-key"));
  CHECK(server::constant_time_equals("", ""));
  CHECK(!server::constant_time_equals("secret-key", "secret"));
  CHECK(!server::constant_time_equals("secret", "secret-key"));
  CHECK(!server::constant_time_equals("secret-key", "secret-kez"));
  CHECK(!server::constant_time_equals("secret-key", "xecret-key"));
  CHECK(!server::constant_time_equals("a", ""));

  // 2. CORS origin list parser
  {
    std::vector<std::string> origins;
    server::append_cors_origins(origins, " https://a.example , ,https://b.example:8443 ");
    CHECK_EQ(origins.size(), (size_t)2);
    CHECK(origins[0] == "https://a.example");
    CHECK(origins[1] == "https://b.example:8443");
  }

  auto tk = make_test_tokenizer();
  server::EchoBackend be(*tk);

  // 3. Auth enabled + default CORS (no ACAO, no wildcard) + --ui "" (404) + --model-id override
  {
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.api_key = "test-secret-123";
    cfg.model_name = "custom-model-v1";
    cfg.ui_path = "";
    server::Server srv(*tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    int port = srv.port();

    // /health and /v1/health remain accessible without auth
    Resp h1 = http_hdr(port, "GET", "/health", {{"Origin", "https://evil.example"}});
    CHECK_EQ(h1.status, 200);
    std::string lh1 = lower_str(h1.headers);
    CHECK(lh1.find("access-control-allow-origin") == std::string::npos);
    CHECK(h1.headers.find('*') == std::string::npos);
    CHECK_EQ(http(port, "GET", "/v1/health").status, 200);

    // --ui "" returns 404 on GET / and GET /index.html
    CHECK_EQ(http(port, "GET", "/").status, 404);
    CHECK_EQ(http(port, "GET", "/index.html").status, 404);

    // OPTIONS without allowlist omits ACAO, Content-Length, and never sends '*'
    Resp opt = http_hdr(port, "OPTIONS", "/v1/chat/completions", {{"Origin", "https://evil.example"}});
    CHECK_EQ(opt.status, 204);
    std::string opt_lh = lower_str(opt.headers);
    CHECK(opt_lh.find("access-control-allow-origin") == std::string::npos);
    CHECK(opt_lh.find("content-length") == std::string::npos);
    CHECK(opt.headers.find('*') == std::string::npos);

    // Protected routes return 401 with WWW-Authenticate: Bearer and authentication_error JSON
    const std::string chat_body = R"({"messages":[{"role":"user","content":"hi"}],"thinking_mode":"chat"})";
    const std::string cmpl_body = R"({"prompt":"hi"})";
    struct RouteCase { const char* method; const char* path; const char* body; };
    RouteCase protected_routes[] = {
        {"GET", "/v1/models", ""},
        {"POST", "/v1/chat/completions", chat_body.c_str()},
        {"POST", "/v1/completions", cmpl_body.c_str()},
        {"GET", "/v1/stats", ""},
        {"GET", "/v1/props", ""},
    };
    for (const auto& rc : protected_routes) {
      Resp r = http(port, rc.method, rc.path, rc.body);
      CHECK_EQ(r.status, 401);
      CHECK(lower_str(r.headers).find("www-authenticate: bearer") != std::string::npos);
      CHECK(json::parse_or_null(r.body)["error"]["type"].str() == "authentication_error");
    }

    // Wrong / prefix / non-Bearer tokens rejected
    CHECK_EQ(http_hdr(port, "GET", "/v1/models", {{"Authorization", "Bearer test-secret-12"}}).status, 401);
    CHECK_EQ(http_hdr(port, "GET", "/v1/models", {{"Authorization", "Bearer wrong"}}).status, 401);
    CHECK_EQ(http_hdr(port, "GET", "/v1/models", {{"Authorization", "Basic dGVzdA=="}}).status, 401);

    // Exact valid Bearer token accepted; custom model_name reported
    const std::vector<std::pair<std::string, std::string>> auth_hdr = {{"Authorization", "Bearer test-secret-123"}};
    Resp m = http_hdr(port, "GET", "/v1/models", auth_hdr);
    CHECK_EQ(m.status, 200);
    CHECK(json::parse_or_null(m.body)["data"][0]["id"].str() == "custom-model-v1");
    Resp pr = http_hdr(port, "GET", "/v1/props", auth_hdr);
    CHECK_EQ(pr.status, 200);
    CHECK(json::parse_or_null(pr.body)["model"].str() == "custom-model-v1");
    CHECK_EQ(http_hdr(port, "GET", "/v1/stats", auth_hdr).status, 200);
    CHECK_EQ(http_hdr(port, "POST", "/v1/chat/completions", auth_hdr, chat_body).status, 200);
    CHECK_EQ(http_hdr(port, "POST", "/v1/completions", auth_hdr, cmpl_body).status, 200);

    // Streaming SSE omits ACAO by default
    Resp sse = http_hdr(port, "POST", "/v1/completions", auth_hdr, R"({"prompt":"hi","stream":true})");
    CHECK_EQ(sse.status, 200);
    CHECK(lower_str(sse.headers).find("access-control-allow-origin") == std::string::npos);
    CHECK(sse.headers.find('*') == std::string::npos);

    srv.stop();
  }

  // 4. Scoped CORS allowlist (exact match + Vary: Origin + no '*' even if '*' in config)
  {
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.cors_origins = {"https://app.example", "*"};
    server::Server srv(*tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    int port = srv.port();

    Resp ok = http_hdr(port, "GET", "/v1/models", {{"Origin", "https://app.example"}});
    CHECK_EQ(ok.status, 200);
    CHECK(ok.headers.find("Access-Control-Allow-Origin: https://app.example") != std::string::npos);
    CHECK(ok.headers.find("Vary: Origin") != std::string::npos);

    Resp opt = http_hdr(port, "OPTIONS", "/v1/chat/completions", {{"Origin", "https://app.example"}});
    CHECK_EQ(opt.status, 204);
    CHECK(opt.headers.find("Access-Control-Allow-Origin: https://app.example") != std::string::npos);
    CHECK(opt.headers.find("Vary: Origin, Access-Control-Request-Headers") != std::string::npos);
    CHECK(opt.headers.find("Access-Control-Allow-Headers: Authorization, Content-Type") != std::string::npos);
    CHECK(lower_str(opt.headers).find("content-length") == std::string::npos);
    CHECK(opt.headers.find('*') == std::string::npos);

    Resp bad = http_hdr(port, "GET", "/v1/models", {{"Origin", "https://other.example"}});
    CHECK_EQ(bad.status, 200);
    CHECK(lower_str(bad.headers).find("access-control-allow-origin") == std::string::npos);

    Resp star = http_hdr(port, "GET", "/v1/models", {{"Origin", "*"}});
    CHECK_EQ(star.status, 200);
    CHECK(lower_str(star.headers).find("access-control-allow-origin") == std::string::npos);

    Resp sse = http_hdr(port, "POST", "/v1/completions", {{"Origin", "https://app.example"}},
                        R"({"prompt":"hi","stream":true})");
    CHECK_EQ(sse.status, 200);
    CHECK(sse.headers.find("Access-Control-Allow-Origin: https://app.example") != std::string::npos);
    CHECK(sse.headers.find("Vary: Origin") != std::string::npos);

    srv.stop();
  }

  // 5. Strict IPv4 host parsing + localhost mapping + non-loopback stderr warning (no secret leak)
  {
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.host = "localhost";
    server::Server srv(*tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    CHECK(srv.host() == "127.0.0.1");
    CHECK(srv.is_loopback());
    srv.stop();
  }
  for (const char* bad_host : {"not-an-ip", "999.1.2.3", ""}) {
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.host = bad_host;
    server::Server srv(*tk, be, cfg);
    std::string err;
    CHECK(!srv.start(&err));
    CHECK(!err.empty());
  }
  {
    int pfd[2];
    CHECK_EQ(pipe(pfd), 0);
    fflush(stderr);
    int saved_stderr = dup(STDERR_FILENO);
    dup2(pfd[1], STDERR_FILENO);
    close(pfd[1]);

    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.host = "0.0.0.0";
    cfg.api_key = "super-secret-never-log";
    server::Server srv(*tk, be, cfg);
    std::string err;
    bool started = srv.start(&err);
    fflush(stderr);
    dup2(saved_stderr, STDERR_FILENO);
    close(saved_stderr);

    std::string captured;
    char buf[1024];
    ssize_t n;
    while ((n = read(pfd[0], buf, sizeof buf)) > 0) captured.append(buf, (size_t)n);
    close(pfd[0]);

    CHECK(started);
    CHECK(!srv.is_loopback());
    CHECK(captured.find("WARNING") != std::string::npos);
    CHECK(captured.find("0.0.0.0") != std::string::npos);
    CHECK(captured.find("super-secret-never-log") == std::string::npos);
    srv.stop();
  }

  // 6. Bounded per-request UI reads (edit-and-reload) + oversized / non-regular UI rejection
  {
    std::string tmp_ui = "/tmp/macseek_test_ui_" + std::to_string(getpid()) + ".html";
    {
      std::ofstream out(tmp_ui, std::ios::binary | std::ios::trunc);
      out << "<html><body>ui-v1</body></html>";
    }
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.ui_path = tmp_ui;
    cfg.max_ui_bytes = 1024;
    server::Server srv(*tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    Resp ui1 = http(srv.port(), "GET", "/");
    CHECK_EQ(ui1.status, 200);
    CHECK(ui1.body == "<html><body>ui-v1</body></html>");

    // Edit file on disk and verify reload sees updated contents without restart
    {
      std::ofstream out(tmp_ui, std::ios::binary | std::ios::trunc);
      out << "<html><body>ui-v2</body></html>";
    }
    Resp ui2 = http(srv.port(), "GET", "/");
    CHECK_EQ(ui2.status, 200);
    CHECK(ui2.body == "<html><body>ui-v2</body></html>");

    // Growing UI file past max_ui_bytes is rejected with 413 on request
    {
      std::ofstream out(tmp_ui, std::ios::binary | std::ios::trunc);
      out << std::string(2048, 'A');
    }
    Resp ui_big = http(srv.port(), "GET", "/");
    CHECK_EQ(ui_big.status, 413);

    // Removing file after start returns 404
    unlink(tmp_ui.c_str());
    Resp ui_gone = http(srv.port(), "GET", "/");
    CHECK_EQ(ui_gone.status, 404);
    srv.stop();

    // Oversized UI fails safely at start()
    {
      std::ofstream out(tmp_ui, std::ios::binary | std::ios::trunc);
      out << std::string(2048, 'A');
    }
    server::Server srv_big(*tk, be, cfg);
    err.clear();
    CHECK(!srv_big.start(&err));
    CHECK(!err.empty());
    unlink(tmp_ui.c_str());

    // Directory path as UI fails safely at start()
    cfg.ui_path = "/tmp";
    server::Server srv_dir(*tk, be, cfg);
    err.clear();
    CHECK(!srv_dir.start(&err));
    CHECK(!err.empty());
  }
}

static void test_gguf_vocab_hardening() {
  const char* tmp = getenv("TMPDIR");
  std::string base = std::string(tmp ? tmp : "/tmp") + "/ms_test_tok_" + std::to_string((long long)getpid()) + "_";
  auto write_file = [](const std::string& p, const std::vector<uint8_t>& b) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!b.empty()) out.write((const char*)b.data(), (std::streamsize)b.size());
    return out.good();
  };
  auto put_raw = [](std::vector<uint8_t>& b, const void* p, size_t n) {
    const auto* s = (const uint8_t*)p;
    b.insert(b.end(), s, s + n);
  };
  auto put_u32 = [&](std::vector<uint8_t>& b, uint32_t v) { put_raw(b, &v, 4); };
  auto put_u64 = [&](std::vector<uint8_t>& b, uint64_t v) { put_raw(b, &v, 8); };
  auto put_str = [&](std::vector<uint8_t>& b, const std::string& s) {
    put_u64(b, s.size());
    put_raw(b, s.data(), s.size());
  };
  auto make_hdr = [&](uint64_t nkv) {
    std::vector<uint8_t> b;
    put_raw(b, "GGUF", 4);
    put_u32(b, 3);
    put_u64(b, 0);
    put_u64(b, nkv);
    return b;
  };
  auto expect_reject = [&](const std::string& tag, const std::vector<uint8_t>& b) {
    std::string p = base + tag + ".gguf";
    CHECK(write_file(p, b));
    std::string err;
    auto tk = tok::Tokenizer::load_from_gguf(p, &err);
    unlink(p.c_str());
    CHECK(!tk && !err.empty());
  };

  // 1. Empty file
  expect_reject("empty", {});

  // 2. Truncated scalars (U8, I8, U16, I16, BOOL at EOF)
  for (uint32_t t : {0u, 1u, 2u, 3u, 7u}) {
    auto b = make_hdr(2);
    put_str(b, "k1"); put_u32(b, t);
    if (t == 2 || t == 3) b.push_back(0x42);  // 1 byte of 2-byte scalar
    expect_reject("trunc_int_" + std::to_string(t), b);
  }

  // 3. Truncated float skips (F32=6, F64=12)
  for (uint32_t t : {6u, 12u}) {
    auto b = make_hdr(2);
    put_str(b, "f"); put_u32(b, t);
    b.push_back(0); b.push_back(0);  // shorter than 4 or 8 bytes
    expect_reject("trunc_flt_" + std::to_string(t), b);
  }

  // 4. Huge string array count (must not reserve(cnt) past EOF)
  {
    auto b = make_hdr(1);
    put_str(b, "tokenizer.ggml.tokens");
    put_u32(b, 9);   // ARR
    put_u32(b, 8);   // STR
    put_u64(b, 1ull << 40);
    expect_reject("huge_str_arr", b);
  }

  // 5. Huge scalar array count that would wrap elem_sz * cnt (4 * ((1<<62)+1) == 4)
  {
    auto b = make_hdr(1);
    put_str(b, "skip_arr");
    put_u32(b, 9);   // ARR
    put_u32(b, 4);   // U32 (4 bytes)
    put_u64(b, (1ull << 62) + 1);
    put_u32(b, 0);
    expect_reject("wrap_scalar_arr", b);
  }

  // 6. Huge token_type array count (must not resize(cnt) past EOF)
  {
    auto b = make_hdr(1);
    put_str(b, "tokenizer.ggml.token_type");
    put_u32(b, 9);   // ARR
    put_u32(b, 5);   // I32
    put_u64(b, 1ull << 30);
    expect_reject("huge_toktype_arr", b);
  }

  // 7. Valid minimal synthetic GGUF vocab (256 GPT-2 byte tokens + <bos>) still loads cleanly
  {
    std::vector<std::string> toks;
    toks.push_back("<bos>");
    for (int x = 0, n = 0; x < 256; x++) {
      bool direct = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
      uint32_t cp = direct ? (uint32_t)x : (uint32_t)(256 + n++);
      std::string s;
      if (cp < 0x80) s += (char)cp;
      else { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
      toks.push_back(std::move(s));
    }
    auto b = make_hdr(6);
    put_str(b, "tokenizer.ggml.model"); put_u32(b, 8); put_str(b, "gpt2");
    put_str(b, "tokenizer.ggml.pre"); put_u32(b, 8); put_str(b, "deepseek-v3");
    put_str(b, "dummy.float"); put_u32(b, 6); float fv = 1.5f; put_raw(b, &fv, 4);
    put_str(b, "tokenizer.ggml.bos_token_id"); put_u32(b, 4); put_u32(b, 0);
    put_str(b, "tokenizer.ggml.tokens"); put_u32(b, 9); put_u32(b, 8); put_u64(b, toks.size());
    for (const auto& s : toks) put_str(b, s);
    put_str(b, "tokenizer.ggml.token_type"); put_u32(b, 9); put_u32(b, 5); put_u64(b, toks.size());
    put_u32(b, 3);  // CONTROL for <bos>
    for (size_t i = 1; i < toks.size(); i++) put_u32(b, 1);  // NORMAL
    std::string p = base + "valid.gguf";
    CHECK(write_file(p, b));
    std::string err;
    auto tk = tok::Tokenizer::load_from_gguf(p, &err);
    unlink(p.c_str());
    CHECK(tk != nullptr);
    if (tk) {
      CHECK_EQ(tk->n_vocab(), 257);
      CHECK_EQ(tk->bos(), 0);
      auto ids = tk->encode("ab");
      CHECK(ids.size() == 2 && tk->decode(ids) == "ab");
    }
  }
}

static tok::VocabData make_test_vocab() {
  // GPT-2 byte-level table for all 256 byte values + DeepSeek special tokens.
  auto gpt2_byte_unicode = [](uint8_t b) -> std::string {
    uint32_t cp = b;
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    if (!direct) {
      int n = 0;
      for (int i = 0; i < (int)b; i++) {
        bool d = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
        if (!d) n++;
      }
      cp = 256u + (uint32_t)n;
    }
    std::string out;
    if (cp < 0x80) out.push_back((char)cp);
    else {
      out.push_back((char)(0xC0 | (cp >> 6)));
      out.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return out;
  };
  tok::VocabData v;
  v.model = "gpt2";
  v.pre = "joyai-llm";
  for (int b = 0; b < 256; b++) {
    v.tokens.push_back(gpt2_byte_unicode((uint8_t)b));
    v.types.push_back(tok::kTokNormal);
  }
  auto add_tok = [&](const std::string& s, int32_t ty) -> int32_t {
    int32_t id = (int32_t)v.tokens.size();
    v.tokens.push_back(s);
    v.types.push_back(ty);
    return id;
  };
  v.bos = add_tok("<｜begin▁of▁sentence｜>", tok::kTokControl);
  v.eos = add_tok("<｜end▁of▁sentence｜>", tok::kTokControl);
  add_tok("<｜User｜>", tok::kTokControl);
  add_tok("<｜Assistant｜>", tok::kTokControl);
  add_tok("<think>", tok::kTokUserDefined);
  add_tok("</think>", tok::kTokUserDefined);
  return v;
}

class TokenizeTestBackend : public server::EchoBackend {
 public:
  TokenizeTestBackend(const tok::Tokenizer& t, int max_ctx) : server::EchoBackend(t, "macseek-tok-test"), max_ctx_(max_ctx) {}
  int max_context() const override { return max_ctx_; }
  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    if (block_gen_.load()) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        in_gen_ = true;
      }
      cv_.notify_all();
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return release_gen_; });
    }
    return server::EchoBackend::generate(prompt, p, emit);
  }
  void enable_block() {
    std::lock_guard<std::mutex> lk(mu_);
    block_gen_ = true;
    in_gen_ = false;
    release_gen_ = false;
  }
  void wait_entered() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return in_gen_; });
  }
  void release() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      release_gen_ = true;
      block_gen_ = false;
    }
    cv_.notify_all();
  }

 private:
  int max_ctx_ = 0;
  std::atomic<bool> block_gen_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  bool in_gen_ = false;
  bool release_gen_ = false;
};

static void test_server_tokenize() {
  tok::Tokenizer tk;
  std::string err;
  CHECK(tk.init(make_test_vocab(), &err));
  TokenizeTestBackend be(tk, 128);
  server::ServerConfig cfg;
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start(&err));
  int port = srv.port();
  CHECK(port > 0);

  // GET /props exposes tokenize: true alongside n_ctx and supported_params
  Resp props = http(port, "GET", "/props");
  CHECK_EQ(props.status, 200);
  json::Value pj = json::parse_or_null(props.body);
  CHECK(pj["tokenize"].as_bool(false) == true);
  CHECK_EQ(pj["n_ctx"].as_int(), 128);
  CHECK(pj["supported_params"].is_array() && pj["supported_params"].size() > 0);

  // Method & validation errors
  CHECK_EQ(http(port, "GET", "/tokenize").status, 405);
  CHECK_EQ(http(port, "GET", "/v1/tokenize").status, 405);
  CHECK_EQ(http(port, "POST", "/v1/tokenize", "{bad").status, 400);
  CHECK_EQ(http(port, "POST", "/v1/tokenize", "{}").status, 400);
  CHECK_EQ(http(port, "POST", "/v1/tokenize", R"({"content":"hi","messages":[{"role":"user","content":"hi"}]})").status, 400);
  CHECK_EQ(http(port, "POST", "/v1/tokenize", R"({"content":123})").status, 400);

  // Raw text mode on /tokenize matches tk.encode()
  const std::string raw = "hello <think> world";
  auto expected_raw = tk.encode(raw, true, false);
  Resp r1 = http(port, "POST", "/tokenize", R"({"content":"hello <think> world","return_tokens":true})");
  CHECK_EQ(r1.status, 200);
  json::Value j1 = json::parse_or_null(r1.body);
  CHECK_EQ(j1["count"].as_int(), (long long)expected_raw.size());
  CHECK_EQ(j1["context_max"].as_int(), 128);
  CHECK_EQ(j1["remaining"].as_int(), (long long)(128 - expected_raw.size()));
  CHECK(j1["tokens"].is_array() && j1["tokens"].size() == expected_raw.size());

  // add_special=true prepends BOS (+1 token)
  auto expected_bos = tk.encode(raw, true, true);
  Resp r2 = http(port, "POST", "/tokenize", R"({"content":"hello <think> world","add_special":true})");
  CHECK_EQ(r2.status, 200);
  json::Value j2 = json::parse_or_null(r2.body);
  CHECK_EQ(j2["count"].as_int(), (long long)expected_bos.size());
  CHECK(j2["tokens"].is_null());

  // Overflow clamps remaining to 0
  std::string big(200, 'a');
  json::Value big_req = json::Value::object();
  big_req.set("content", json::Value(big));
  Resp r_big = http(port, "POST", "/v1/tokenize", big_req.dump());
  CHECK_EQ(r_big.status, 200);
  json::Value j_big = json::parse_or_null(r_big.body);
  CHECK(j_big["count"].as_int() > 128);
  CHECK_EQ(j_big["remaining"].as_int(), 0);

  // Chat mode on /v1/tokenize matches /v1/chat/completions usage.prompt_tokens exactly
  const std::string chat_body =
      R"({"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hello world"}],"chat_template_kwargs":{"thinking_mode":"chat"},"reasoning_effort":"high"})";
  Resp t_chat = http(port, "POST", "/v1/tokenize", chat_body);
  CHECK_EQ(t_chat.status, 200);
  json::Value jt = json::parse_or_null(t_chat.body);
  Resp c_chat = http(port, "POST", "/v1/chat/completions", chat_body);
  CHECK_EQ(c_chat.status, 200);
  json::Value jc = json::parse_or_null(c_chat.body);
  CHECK_EQ(jt["count"].as_int(), jc["usage"]["prompt_tokens"].as_int());
  CHECK_EQ(jt["context_max"].as_int(), 128);
  CHECK_EQ(jt["remaining"].as_int(), 128 - jt["count"].as_int());

  // Non-blocking: POST /v1/tokenize succeeds while generation holds gen_mu_
  be.enable_block();
  Resp gen_resp;
  std::thread gen_thr([&] { gen_resp = http(port, "POST", "/v1/chat/completions", chat_body); });
  be.wait_entered();
  Resp t_conc = http(port, "POST", "/v1/tokenize", chat_body);
  CHECK_EQ(t_conc.status, 200);
  CHECK_EQ(json::parse_or_null(t_conc.body)["count"].as_int(), jt["count"].as_int());
  be.release();
  gen_thr.join();
  CHECK_EQ(gen_resp.status, 200);

  srv.stop();

  // Auth & CORS hardening on /v1/tokenize
  {
    server::ServerConfig acfg;
    acfg.port = 0;
    acfg.api_key = "tok-secret";
    acfg.cors_origins = {"https://allowed.example"};
    server::Server asrv(tk, be, acfg);
    CHECK(asrv.start(&err));
    int aport = asrv.port();
    CHECK(aport > 0);
    // Missing Bearer token -> 401
    CHECK_EQ(http(aport, "POST", "/v1/tokenize", R"({"content":"hi"})").status, 401);
    // Valid Bearer token + allowed Origin -> 200 with scoped Access-Control-Allow-Origin
    Resp ok = http_hdr(aport, "POST", "/v1/tokenize",
                       {{"Authorization", "Bearer tok-secret"}, {"Origin", "https://allowed.example"}},
                       R"({"content":"hi"})");
    CHECK_EQ(ok.status, 200);
    CHECK(ok.headers.find("Access-Control-Allow-Origin: https://allowed.example") != std::string::npos);
    // Disallowed Origin -> 403 Forbidden and no wildcard or reflected ACAO
    Resp denied = http_hdr(aport, "POST", "/v1/tokenize",
                           {{"Authorization", "Bearer tok-secret"}, {"Origin", "https://evil.example"}},
                           R"({"content":"hi"})");
    CHECK_EQ(denied.status, 403);
    CHECK(denied.headers.find("Access-Control-Allow-Origin:") == std::string::npos);
    asrv.stop();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Model-free regression tests (synthetic VocabData via Tokenizer::init)
static std::unique_ptr<tok::Tokenizer> make_synthetic_tokenizer() {
  tok::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "joyai-llm";
  int n_extra = 0;
  for (int b = 0; b < 256; b++) {
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + n_extra++);
    std::string s;
    if (cp < 0x80) s += (char)cp;
    else { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
    vd.tokens.push_back(std::move(s));
    vd.types.push_back(tok::kTokNormal);
  }
  auto add_tok = [&](const std::string& t, tok::TokenType ty) -> int32_t {
    int32_t id = (int32_t)vd.tokens.size();
    vd.tokens.push_back(t);
    vd.types.push_back(ty);
    return id;
  };
  add_tok("aa", tok::kTokNormal);
  add_tok("aaaa", tok::kTokNormal);
  add_tok("aaaaaaaa", tok::kTokNormal);
  vd.merges = {"a a", "aa aa", "aaaa aaaa"};

  vd.bos = add_tok("<｜begin▁of▁sentence｜>", tok::kTokControl);
  vd.eos = add_tok("<｜end▁of▁sentence｜>", tok::kTokControl);
  add_tok("<｜User｜>", tok::kTokControl);
  add_tok("<｜Assistant｜>", tok::kTokControl);
  add_tok("<｜System｜>", tok::kTokControl);
  add_tok("<think>", tok::kTokUserDefined);
  add_tok("</think>", tok::kTokUserDefined);
  add_tok("｜DSML｜", tok::kTokUserDefined);
  // Multi-kilobyte token so stalled-client tests reliably saturate kernel TCP buffers on both macOS and Linux.
  add_tok(std::string(4096, 'A'), tok::kTokNormal);

  auto tk = std::make_unique<tok::Tokenizer>();
  std::string err;
  bool ok = tk->init(std::move(vd), &err);
  if (!ok) fprintf(stderr, "synthetic tokenizer init failed: %s\n", err.c_str());
  CHECK(ok);
  return tk;
}

class StallTestBackend : public server::Backend {
 public:
  StallTestBackend(const tok::Tokenizer& t, int32_t big_tok, int32_t small_tok)
      : t_(t), big_tok_(big_tok), small_tok_(small_tok) {}
  std::string model_id() const override { return "stall-test-model"; }

  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    const int call_idx = call_count_.fetch_add(1);
    const bool is_bulk = p.max_tokens >= 100;
    if (is_bulk) {
      std::lock_guard<std::mutex> lk(mu_);
      bulk_started_ = true;
      cv_.notify_all();
    }
    const int limit = p.max_tokens > 0 ? p.max_tokens : 4;
    const int32_t tok = is_bulk ? big_tok_ : small_tok_;
    Timer td;
    int emitted = 0;
    server::Finish fin = server::Finish::Stop;
    for (int i = 0; i < limit; i++) {
      emitted++;
      if (!emit(tok)) {
        fin = server::Finish::Cancelled;
        break;
      }
      if (is_bulk && (i % 16) == 15) std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if (fin == server::Finish::Stop) emit(t_.eos());
    {
      std::lock_guard<std::mutex> lk(mu_);
      last_.prompt_n = (int)prompt.size();
      last_.predicted_n = emitted;
      last_.predicted_ms = td.ms();
      if (is_bulk) {
        bulk_finish_ = fin;
        bulk_done_ = true;
        cv_.notify_all();
      }
      (void)call_idx;
    }
    return fin;
  }

  server::GenStats last_stats() const override {
    std::lock_guard<std::mutex> lk(mu_);
    return last_;
  }

  void reset_bulk() {
    std::lock_guard<std::mutex> lk(mu_);
    bulk_started_ = false;
    bulk_done_ = false;
    bulk_finish_ = server::Finish::Stop;
  }

  bool wait_bulk_started(int timeout_ms) {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return bulk_started_; });
  }

  bool wait_bulk_done(int timeout_ms, server::Finish* fin_out = nullptr) {
    std::unique_lock<std::mutex> lk(mu_);
    bool ok = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return bulk_done_; });
    if (ok && fin_out) *fin_out = bulk_finish_;
    return ok;
  }

 private:
  const tok::Tokenizer& t_;
  int32_t big_tok_;
  int32_t small_tok_;
  std::atomic<int> call_count_{0};
  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool bulk_started_ = false;
  bool bulk_done_ = false;
  server::Finish bulk_finish_ = server::Finish::Stop;
  server::GenStats last_;
};

static int connect_with_rcvbuf(int port, int rcvbuf) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  if (rcvbuf > 0) setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof rcvbuf);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (connect(fd, (sockaddr*)&a, sizeof a) != 0) { close(fd); return -1; }
  return fd;
}

static void test_server_async_sse(const tok::Tokenizer& tk) {
  const int32_t big_tok = tk.find_token(std::string(4096, 'A'));
  const int32_t small_tok = tk.find_token("a");
  CHECK(big_tok >= 0 && small_tok >= 0);

  // 1. Keep-alive connection reuse after a healthy SSE stream.
  {
    server::EchoBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    int fd = connect_to(srv.port());
    CHECK(fd >= 0);
    std::string body1 = R"({"messages":[{"role":"user","content":"hello"}],"thinking_mode":"chat","stream":true})";
    std::string req1 = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                       "Content-Length: " + std::to_string(body1.size()) + "\r\n\r\n" + body1;
    CHECK(server::send_all(fd, req1.data(), req1.size()));
    std::string buf;
    Resp r1, r2;
    CHECK(read_resp(fd, buf, r1));
    CHECK_EQ(r1.status, 200);
    bool done = false;
    auto ev = sse_events(r1.body, &done);
    CHECK(done);
    std::string acc;
    for (const auto& e : ev) acc += e["choices"][0]["delta"]["content"].as_string();
    CHECK(acc == "hello");

    // Second request on the exact same keep-alive connection.
    std::string req2 = "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    CHECK(server::send_all(fd, req2.data(), req2.size()));
    CHECK(read_resp(fd, buf, r2));
    CHECK_EQ(r2.status, 200);
    CHECK(r2.body.find("macseek-echo") != std::string::npos);
    close(fd);
    srv.stop();
  }

  // 2. Stalled streaming client unblocks concurrent inference on both /v1/chat/completions and /v1/completions.
  for (int ep = 0; ep < 2; ep++) {
    StallTestBackend be(tk, big_tok, small_tok);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.send_timeout_ms = 150;
    cfg.sse_max_queued_chunks = 16;
    cfg.sse_max_queued_bytes = 32768;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    int port = srv.port();

    int stalled_fd = connect_with_rcvbuf(port, 4096);
    CHECK(stalled_fd >= 0);
    std::string path = ep == 0 ? "/v1/chat/completions" : "/v1/completions";
    std::string body_a =
        ep == 0 ? R"({"messages":[{"role":"user","content":"stall"}],"thinking_mode":"chat","stream":true,"max_tokens":4000})"
                : R"({"prompt":"stall","stream":true,"max_tokens":4000})";
    std::string req_a = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                        "Content-Length: " + std::to_string(body_a.size()) + "\r\n\r\n" + body_a;
    CHECK(server::send_all(stalled_fd, req_a.data(), req_a.size()));
    CHECK(be.wait_bulk_started(2000));

    // Client B issues a concurrent request while Client A never reads from its socket.
    Timer t_b;
    Resp rb = http(port, "POST", "/v1/chat/completions",
                   R"({"messages":[{"role":"user","content":"ok"}],"thinking_mode":"chat","stream":false,"max_tokens":3})");
    double b_ms = t_b.ms();
    CHECK_EQ(rb.status, 200);
    CHECK(json::parse_or_null(rb.body)["choices"][0]["message"]["content"].str() == "aaa");
    CHECK(b_ms < 2000.0);

    server::Finish bulk_fin = server::Finish::Stop;
    CHECK(be.wait_bulk_done(2000, &bulk_fin));
    CHECK(bulk_fin == server::Finish::Cancelled);

    // Client A's socket must be closed by the server after stream failure (no keep-alive reuse after partial frame).
    {
      timeval rtv{2, 0};
      setsockopt(stalled_fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof rtv);
      char drain[8192];
      bool saw_eof = false;
      while (true) {
        ssize_t k = recv(stalled_fd, drain, sizeof drain, 0);
        if (k == 0) { saw_eof = true; break; }
        if (k < 0) { saw_eof = (errno == ECONNRESET); break; }
      }
      CHECK(saw_eof);
    }
    close(stalled_fd);
    srv.stop();
  }

  // 3a. Bounded queue cap cancels generation and releases gen_mu_ much faster than a long SO_SNDTIMEO.
  {
    StallTestBackend be(tk, big_tok, small_tok);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.send_timeout_ms = 4000;
    cfg.sse_max_queued_chunks = 8;
    cfg.sse_max_queued_bytes = 16384;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));

    int stalled_fd = connect_with_rcvbuf(srv.port(), 4096);
    CHECK(stalled_fd >= 0);
    std::string body_a =
        R"({"messages":[{"role":"user","content":"stall"}],"thinking_mode":"chat","stream":true,"max_tokens":4000})";
    std::string req_a = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                        "Content-Length: " + std::to_string(body_a.size()) + "\r\n\r\n" + body_a;
    CHECK(server::send_all(stalled_fd, req_a.data(), req_a.size()));
    CHECK(be.wait_bulk_started(2000));

    Timer t_b;
    Resp rb = http(srv.port(), "POST", "/v1/chat/completions",
                   R"({"messages":[{"role":"user","content":"fast"}],"thinking_mode":"chat","stream":false,"max_tokens":2})");
    double b_ms = t_b.ms();
    CHECK_EQ(rb.status, 200);
    CHECK(b_ms < 1500.0);  // must complete well before the 4000 ms SO_SNDTIMEO

    server::Finish bulk_fin = server::Finish::Stop;
    CHECK(be.wait_bulk_done(1500, &bulk_fin));
    CHECK(bulk_fin == server::Finish::Cancelled);

    close(stalled_fd);
    srv.stop();
  }

  // 3b. SO_SNDTIMEO alone cancels a stalled writer even with unbounded queue limits.
  {
    StallTestBackend be(tk, big_tok, small_tok);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.send_timeout_ms = 150;
    cfg.sse_max_queued_chunks = 0;
    cfg.sse_max_queued_bytes = 0;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));

    int stalled_fd = connect_with_rcvbuf(srv.port(), 4096);
    CHECK(stalled_fd >= 0);
    std::string body_a =
        R"({"messages":[{"role":"user","content":"timeout"}],"thinking_mode":"chat","stream":true,"max_tokens":20000})";
    std::string req_a = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                        "Content-Length: " + std::to_string(body_a.size()) + "\r\n\r\n" + body_a;
    CHECK(server::send_all(stalled_fd, req_a.data(), req_a.size()));
    CHECK(be.wait_bulk_started(2000));

    Timer t_b;
    Resp rb = http(srv.port(), "POST", "/v1/chat/completions",
                   R"({"messages":[{"role":"user","content":"after"}],"thinking_mode":"chat","stream":false,"max_tokens":2})");
    double b_ms = t_b.ms();
    CHECK_EQ(rb.status, 200);
    CHECK(b_ms < 2000.0);

    server::Finish bulk_fin = server::Finish::Stop;
    CHECK(be.wait_bulk_done(2000, &bulk_fin));
    CHECK(bulk_fin == server::Finish::Cancelled);

    close(stalled_fd);
    srv.stop();
  }

  // 4. Stress test: rapid client disconnects (FIN & RST) mid-stream and clean Server::stop().
  {
    StallTestBackend be(tk, big_tok, small_tok);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.send_timeout_ms = 100;
    cfg.sse_max_queued_chunks = 32;
    cfg.sse_max_queued_bytes = 65536;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    for (int i = 0; i < 20; i++) {
      int fd = connect_with_rcvbuf(srv.port(), 4096);
      CHECK(fd >= 0);
      std::string body =
          R"({"messages":[{"role":"user","content":"disc"}],"thinking_mode":"chat","stream":true,"max_tokens":500})";
      std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                        "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
      server::send_all(fd, req.data(), req.size());
      if (i % 2 == 0) {
        char tmp[128];
        (void)recv(fd, tmp, sizeof tmp, 0);
      }
      if (i % 3 == 0) {
        linger lg{1, 0};  // force TCP RST on close
        setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof lg);
      }
      close(fd);
    }
    // Verify server still serves healthy requests cleanly after disconnect storm.
    Resp ok_r = http(srv.port(), "GET", "/health");
    CHECK_EQ(ok_r.status, 200);
    srv.stop();
  }
}

class BoundedEchoBackend : public server::EchoBackend {
 public:
  BoundedEchoBackend(const tok::Tokenizer& t, int max_ctx) : EchoBackend(t), max_ctx_(max_ctx) {}
  int max_context() const override { return max_ctx_; }
  server::GenError last_error() const override { return err_; }
  void force_error(int status, std::string type, std::string msg, std::string code = "") {
    fail_ = true;
    err_ = server::GenError{status, std::move(type), std::move(code), std::move(msg)};
  }
  void clear_error() {
    fail_ = false;
    err_ = server::GenError{};
  }
  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    calls++;
    if (fail_) return server::Finish::Error;
    return EchoBackend::generate(prompt, p, emit);
  }
  std::atomic<int> calls{0};

 private:
  int max_ctx_;
  bool fail_ = false;
  server::GenError err_;
};

static void test_server_validation() {
  auto tk = make_synthetic_tokenizer();
  CHECK(tk != nullptr);
  if (!tk) return;
  const int32_t n_vocab = tk->n_vocab();

  BoundedEchoBackend be(*tk, /*max_ctx=*/32);
  server::ServerConfig cfg;
  cfg.port = 0;
  server::Server srv(*tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  int port = srv.port();
  CHECK(port > 0);

  auto check_400 = [&](const std::string& path, const std::string& body, const char* expected_code = nullptr) {
    int before = be.calls.load();
    Resp r = http(port, "POST", path, body);
    CHECK_EQ(r.status, 400);
    CHECK(r.headers.find("application/json") != std::string::npos);
    CHECK(r.headers.find("text/event-stream") == std::string::npos);
    json::Value parsed = json::parse_or_null(r.body);
    CHECK(parsed["error"]["message"].is_string());
    if (expected_code) CHECK_EQ(parsed["error"]["code"].as_string(), std::string(expected_code));
    CHECK_EQ(be.calls.load(), before);
  };

  // Out-of-range and malformed /v1/completions token IDs
  check_400("/v1/completions", R"({"prompt": [-1]})");
  check_400("/v1/completions", "{\"prompt\": [" + std::to_string(n_vocab) + "]}");
  check_400("/v1/completions", "{\"prompt\": [7, " + std::to_string(n_vocab + 50) + "]}");
  check_400("/v1/completions", R"({"prompt": [7, 1.5]})");
  check_400("/v1/completions", R"({"prompt": [7, 1e30]})");
  check_400("/v1/completions", R"({"prompt": [7, NaN]})");
  check_400("/v1/completions", R"({"prompt": [7, "bad"]})");
  check_400("/v1/completions", R"({"prompt": []})");
  check_400("/v1/completions", R"({"prompt": ""})");
  check_400("/v1/completions", R"({"prompt": "", "stream": true})");

  // Valid numeric token array succeeds
  {
    Resp r = http(port, "POST", "/v1/completions", R"({"prompt": [7, 8, 9]})");
    CHECK_EQ(r.status, 200);
  }

  // Invalid sampling parameters on /v1/completions and /v1/chat/completions
  const std::string chat_base = R"("messages":[{"role":"user","content":"hi"}],"thinking_mode":"chat")";
  check_400("/v1/completions", R"({"prompt": "hi", "max_tokens": 0})");
  check_400("/v1/completions", R"({"prompt": "hi", "max_tokens": -1})");
  check_400("/v1/completions", R"({"prompt": "hi", "max_completion_tokens": 0})");
  check_400("/v1/completions", R"({"prompt": "hi", "max_completion_tokens": -5})");
  check_400("/v1/completions", R"({"prompt": "hi", "max_tokens": 1.5})");
  check_400("/v1/completions", R"({"prompt": "hi", "temperature": -0.1})");
  check_400("/v1/completions", R"({"prompt": "hi", "temperature": 2.1})");
  check_400("/v1/completions", R"({"prompt": "hi", "temperature": NaN})");
  check_400("/v1/completions", R"({"prompt": "hi", "temperature": Infinity})");
  check_400("/v1/completions", R"({"prompt": "hi", "top_p": -0.01})");
  check_400("/v1/completions", R"({"prompt": "hi", "top_p": 1.1})");
  check_400("/v1/completions", R"({"prompt": "hi", "top_p": NaN})");
  check_400("/v1/completions", R"({"prompt": "hi", "top_p": Infinity})");
  check_400("/v1/completions", R"({"prompt": "hi", "top_k": -1})");
  check_400("/v1/completions", R"({"prompt": "hi", "min_p": -0.01})");
  check_400("/v1/completions", R"({"prompt": "hi", "min_p": 1.01})");
  check_400("/v1/completions", R"({"prompt": "hi", "repetition_penalty": 0.0})");
  check_400("/v1/completions", R"({"prompt": "hi", "repetition_penalty": -1.0})");
  check_400("/v1/completions", R"({"prompt": "hi", "repeat_penalty": 0.0})");
  check_400("/v1/completions", R"({"prompt": "hi", "repeat_last_n": -2})");
  check_400("/v1/completions", R"({"prompt": "hi", "presence_penalty": -2.1})");
  check_400("/v1/completions", R"({"prompt": "hi", "presence_penalty": 2.1})");
  check_400("/v1/completions", R"({"prompt": "hi", "frequency_penalty": -2.1})");
  check_400("/v1/completions", R"({"prompt": "hi", "frequency_penalty": 2.1})");
  check_400("/v1/chat/completions", "{" + chat_base + R"(,"temperature":3.0})");
  check_400("/v1/chat/completions", "{" + chat_base + R"(,"max_tokens":0})");
  check_400("/v1/chat/completions", "{" + chat_base + R"(,"top_p":-0.01})");

  // top_p == 0.0 is accepted on both completion endpoints
  {
    Resp r = http(port, "POST", "/v1/completions", R"({"prompt": "hi", "top_p": 0.0})");
    CHECK_EQ(r.status, 200);
    Resp r2 = http(port, "POST", "/v1/chat/completions", "{" + chat_base + R"(,"top_p":0.0})");
    CHECK_EQ(r2.status, 200);
  }

  // repeat_last_n == -1 (full-context penalty) is accepted
  {
    Resp r = http(port, "POST", "/v1/completions", R"({"prompt": "hi", "repeat_last_n": -1, "repetition_penalty": 1.1})");
    CHECK_EQ(r.status, 200);
  }

  // logit_bias validation: key parsing, vocab bounds, bias bounds, max entries (256)
  check_400("/v1/completions", R"({"prompt": "hi", "logit_bias": {"abc": 1.0}})");
  check_400("/v1/completions", R"({"prompt": "hi", "logit_bias": {"7x": 1.0}})");
  check_400("/v1/completions", R"({"prompt": "hi", "logit_bias": {"-1": 1.0}})");
  check_400("/v1/completions", "{\"prompt\": \"hi\", \"logit_bias\": {\"" + std::to_string(n_vocab) + "\": 1.0}}");
  check_400("/v1/completions", R"({"prompt": "hi", "logit_bias": {"7": 100.1}})");
  check_400("/v1/completions", R"({"prompt": "hi", "logit_bias": {"7": -100.1}})");
  check_400("/v1/completions", R"({"prompt": "hi", "logit_bias": {"7": NaN}})");
  check_400("/v1/completions", R"({"prompt": "hi", "logit_bias": []})");
  {
    json::Value lb = json::Value::object();
    for (int i = 0; i < 257; i++) lb.set(std::to_string(i), json::Value(1.0));
    json::Value rq = json::Value::object();
    rq.set("prompt", json::Value("hi"));
    rq.set("logit_bias", std::move(lb));
    check_400("/v1/completions", rq.dump());
  }
  {
    Resp r = http(port, "POST", "/v1/completions", R"({"prompt": "hi", "logit_bias": {"7": 10.0, "8": -100.0, "9": 100.0}})");
    CHECK_EQ(r.status, 200);
  }

  // Oversized stop lists (> 16 strings or > 256 bytes)
  {
    json::Value stops = json::Value::array();
    for (int i = 0; i < 17; i++) stops.push_back(json::Value("s" + std::to_string(i)));
    json::Value rq = json::Value::object();
    rq.set("prompt", json::Value("hi"));
    rq.set("stop", std::move(stops));
    check_400("/v1/completions", rq.dump());
  }
  {
    json::Value stops = json::Value::array();
    for (int i = 0; i < 16; i++) stops.push_back(json::Value("s" + std::to_string(i)));
    json::Value rq = json::Value::object();
    rq.set("prompt", json::Value("hi"));
    rq.set("stop", std::move(stops));
    CHECK_EQ(http(port, "POST", "/v1/completions", rq.dump()).status, 200);
  }
  {
    json::Value rq = json::Value::object();
    rq.set("prompt", json::Value("hi"));
    rq.set("stop", json::Value(std::string(257, 'a')));
    check_400("/v1/completions", rq.dump());
    rq.set("stop", json::Value(std::string(256, 'a')));
    CHECK_EQ(http(port, "POST", "/v1/completions", rq.dump()).status, 200);
  }
  check_400("/v1/completions", R"({"prompt": "hi", "stop": 123})");
  check_400("/v1/completions", R"({"prompt": "hi", "stop": ["ok", 42]})");

  // Oversized prompts rejected with HTTP 400 + context_length_exceeded before SSE or locking
  const std::string long_text(40, 'x');  // >= 32 tokens with byte-level synthetic tokenizer
  check_400("/v1/completions", "{\"prompt\": \"" + long_text + "\", \"stream\": false}", "context_length_exceeded");
  check_400("/v1/completions", "{\"prompt\": \"" + long_text + "\", \"stream\": true}", "context_length_exceeded");
  check_400("/v1/chat/completions",
            R"({"messages":[{"role":"user","content":")" + long_text + R"("}],"thinking_mode":"chat","stream":false})",
            "context_length_exceeded");
  check_400("/v1/chat/completions",
            R"({"messages":[{"role":"user","content":")" + long_text + R"("}],"thinking_mode":"chat","stream":true})",
            "context_length_exceeded");

  // Backend Finish::Error mapping: HTTP 400/500 JSON for non-streaming and SSE error event for streaming
  {
    be.force_error(500, "server_error", "prefill boom");
    Resp rc = http(port, "POST", "/v1/chat/completions", "{" + chat_base + "}");
    CHECK_EQ(rc.status, 500);
    json::Value jc = json::parse_or_null(rc.body);
    CHECK_EQ(jc["error"]["type"].as_string(), std::string("server_error"));
    CHECK_EQ(jc["error"]["message"].as_string(), std::string("prefill boom"));

    Resp rcs = http(port, "POST", "/v1/chat/completions", "{" + chat_base + R"(,"stream":true})");
    CHECK_EQ(rcs.status, 200);
    bool done = false;
    auto ev = sse_events(rcs.body, &done);
    CHECK(done && !ev.empty());
    CHECK_EQ(ev.back()["error"]["message"].as_string(), std::string("prefill boom"));

    be.force_error(400, "invalid_request_error", "ctx overflow", "context_length_exceeded");
    Resp rcm = http(port, "POST", "/v1/completions", R"({"prompt": "hi"})");
    CHECK_EQ(rcm.status, 400);
    json::Value jcm = json::parse_or_null(rcm.body);
    CHECK_EQ(jcm["error"]["code"].as_string(), std::string("context_length_exceeded"));

    Resp rcms = http(port, "POST", "/v1/completions", R"({"prompt": "hi", "stream": true})");
    CHECK_EQ(rcms.status, 200);
    bool done2 = false;
    auto ev2 = sse_events(rcms.body, &done2);
    CHECK(done2 && !ev2.empty());
    CHECK_EQ(ev2.back()["error"]["code"].as_string(), std::string("context_length_exceeded"));
    be.clear_error();
  }

  // Short valid chat request succeeds on bounded backend
  {
    Resp r = http(port, "POST", "/v1/chat/completions", "{" + chat_base + "}");
    CHECK_EQ(r.status, 200);
  }

  srv.stop();
}

static void test_synthetic_bpe_and_cache(const tok::Tokenizer& tk) {
  // Long ASCII run (> 4096 bytes): split inside encode_raw while pretokenize stays intact.
  std::string long_ascii(100000, 'a');
  auto pieces = tk.pretokenize(long_ascii);
  CHECK_EQ(pieces.size(), (size_t)1);
  CHECK_EQ(pieces[0].size(), long_ascii.size());
  auto ids = tk.encode(long_ascii);
  CHECK_EQ(ids.size(), (size_t)(100000 / 8));
  CHECK(tk.decode(ids) == long_ascii);

  // Non-multiple of 4096 ASCII run
  std::string odd_ascii(10003, 'a');
  auto odd_ids = tk.encode(odd_ascii);
  CHECK(tk.decode(odd_ids) == odd_ascii);

  // Multi-byte UTF-8 runs where 4096 lands on a continuation byte (2-byte 'é' and 3-byte '中').
  std::string long_utf8_2 = "a";
  for (int i = 0; i < 3000; i++) long_utf8_2 += "é";
  auto p2 = tk.pretokenize(long_utf8_2);
  CHECK_EQ(p2.size(), (size_t)1);
  CHECK_EQ(p2[0].size(), long_utf8_2.size());
  auto ids_u2 = tk.encode(long_utf8_2);
  CHECK(tk.decode(ids_u2) == long_utf8_2);

  std::string long_utf8_3 = "a";
  for (int i = 0; i < 2000; i++) long_utf8_3 += "中";
  auto ids_u3 = tk.encode(long_utf8_3);
  CHECK(tk.decode(ids_u3) == long_utf8_3);

  // Cache cap (> 65536 distinct short pieces) + post-cap lookups.
  std::string many_pieces;
  many_pieces.reserve(70000 * 7);
  auto make_word = [](uint32_t x) {
    char buf[7];
    buf[0] = ' ';
    for (int i = 0; i < 5; i++) {
      buf[1 + i] = (char)('a' + (x % 26));
      x /= 26;
    }
    buf[6] = '\0';
    return std::string(buf, 6);
  };
  for (uint32_t i = 0; i < 70000; i++) many_pieces += make_word(i);
  for (uint32_t i = 0; i < 1000; i++) many_pieces += make_word(i);
  auto many_ids = tk.encode(many_pieces);
  CHECK(tk.decode(many_ids) == many_pieces);

  // Unseeded FNV-1a bucket-colliding short pieces (low 10 bits equal to 0).
  auto unseeded_fnv1a = [](std::string_view s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
  };
  std::string colliding;
  uint32_t found = 0;
  for (uint32_t i = 0; found < 2048; i++) {
    std::string w = make_word(i);
    if ((unseeded_fnv1a(w) & 0x3FFu) == 0) {
      colliding += w;
      found++;
    }
  }
  auto col_ids = tk.encode(colliding);
  CHECK(tk.decode(col_ids) == colliding);

  // Below vs above 512-byte cache threshold: identical token IDs per unit and exact round-trip.
  {
    const std::string unit = " aaaaaaaa 12345 你好world!! \n";
    auto unit_ids = tk.encode(unit, true, false);
    CHECK(tk.decode(unit_ids) == unit);
    for (int reps : {1, 2, 10, 15, 20, 40}) {
      std::string s;
      std::vector<int32_t> want;
      for (int r = 0; r < reps; r++) {
        s += unit;
        want.insert(want.end(), unit_ids.begin(), unit_ids.end());
      }
      auto got = tk.encode(s, true, false);
      CHECK(got == want);
      CHECK(tk.decode(got) == s);
    }
    // Exact boundary lengths around 512 bytes (511, 512, 513).
    for (size_t target_len : {(size_t)41, (size_t)511, (size_t)512, (size_t)513, (size_t)2048}) {
      std::string s;
      while (s.size() < target_len) s += "aaaaaaaa ";
      s.resize(target_len);
      auto ids_b = tk.encode(s, true, false);
      CHECK(tk.decode(ids_b) == s);
      std::vector<int32_t> appended;
      tk.encode_append(s, appended, true);
      CHECK(ids_b == appended);
    }
  }

  // Overlapping special tokens with parse_special true/false, exercising both <= 64 (vector) and > 64 (set) paths.
  {
    tok::VocabData vd;
    vd.model = "gpt2";
    vd.pre = "joyai-llm";
    int n_extra = 0;
    for (int b = 0; b < 256; b++) {
      bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + n_extra++);
      std::string s;
      if (cp < 0x80) s += (char)cp;
      else { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
      vd.tokens.push_back(std::move(s));
      vd.types.push_back(tok::kTokNormal);
    }
    auto add_s = [&](const std::string& t, tok::TokenType ty) -> int32_t {
      int32_t id = (int32_t)vd.tokens.size();
      vd.tokens.push_back(t);
      vd.types.push_back(ty);
      return id;
    };
    const int32_t id_ctrl_long = add_s("<|abcd|>", tok::kTokControl);
    const int32_t id_ctrl_l = add_s("<|ab", tok::kTokControl);
    const int32_t id_ctrl_r = add_s("cd|>", tok::kTokControl);
    const int32_t id_ud_mid = add_s("|abcd|", tok::kTokUserDefined);
    const int32_t id_ud_bc = add_s("bc", tok::kTokUserDefined);
    const int32_t id_unk_ab = add_s("ab", tok::kTokUnknown);
    (void)id_ctrl_l;
    (void)id_ctrl_r;

    tok::Tokenizer overlap_tk;
    std::string err;
    CHECK(overlap_tk.init(std::move(vd), &err));

    const std::string pat = " x<|abcd|>y<|ab<|abcd|>cd|>z|abcd|abbc ";
    auto ids_true_1 = overlap_tk.encode(pat, /*parse_special=*/true, false);
    auto ids_false_1 = overlap_tk.encode(pat, /*parse_special=*/false, false);
    CHECK(overlap_tk.decode(ids_true_1, true) == pat);
    CHECK(overlap_tk.decode(ids_false_1, true) == pat);
    // With parse_special=true, <|abcd|> wins over <|ab, cd|>, |abcd|, ab, bc.
    CHECK(std::find(ids_true_1.begin(), ids_true_1.end(), id_ctrl_long) != ids_true_1.end());
    CHECK(std::find(ids_true_1.begin(), ids_true_1.end(), id_ud_mid) != ids_true_1.end());
    CHECK(std::find(ids_true_1.begin(), ids_true_1.end(), id_unk_ab) != ids_true_1.end());
    CHECK(std::find(ids_true_1.begin(), ids_true_1.end(), id_ud_bc) != ids_true_1.end());
    // With parse_special=false, control and unknown tokens are ignored while user-defined tokens still match.
    CHECK(std::find(ids_false_1.begin(), ids_false_1.end(), id_ctrl_long) == ids_false_1.end());
    CHECK(std::find(ids_false_1.begin(), ids_false_1.end(), id_unk_ab) == ids_false_1.end());
    CHECK(std::find(ids_false_1.begin(), ids_false_1.end(), id_ud_mid) != ids_false_1.end());
    CHECK(std::find(ids_false_1.begin(), ids_false_1.end(), id_ud_bc) != ids_false_1.end());

    // Repeat 25x so occ.size() > 64 (exercises Fenwick-tree sorted-interval path) and verify identical per-copy IDs.
    std::string pat_many;
    std::vector<int32_t> want_true_many, want_false_many;
    const std::string sep = "\n";
    auto sep_ids = overlap_tk.encode(sep, true, false);
    for (int r = 0; r < 25; r++) {
      pat_many += pat;
      pat_many += sep;
      want_true_many.insert(want_true_many.end(), ids_true_1.begin(), ids_true_1.end());
      want_true_many.insert(want_true_many.end(), sep_ids.begin(), sep_ids.end());
      want_false_many.insert(want_false_many.end(), ids_false_1.begin(), ids_false_1.end());
      want_false_many.insert(want_false_many.end(), sep_ids.begin(), sep_ids.end());
    }
    CHECK(overlap_tk.encode(pat_many, true, false) == want_true_many);
    CHECK(overlap_tk.encode(pat_many, false, false) == want_false_many);

    // Touching endpoints ([a,b) followed immediately by [b,c)) and chained overlaps above 64 matches.
    const std::string touch = "<|abcd|><|abcd|>abbc|abcd|<|abcd|>cd|><|ab";
    auto touch_true_1 = overlap_tk.encode(touch, true, false);
    auto touch_false_1 = overlap_tk.encode(touch, false, false);
    std::string touch_many;
    std::vector<int32_t> want_touch_true, want_touch_false;
    for (int r = 0; r < 20; r++) {
      touch_many += touch;
      touch_many += sep;
      want_touch_true.insert(want_touch_true.end(), touch_true_1.begin(), touch_true_1.end());
      want_touch_true.insert(want_touch_true.end(), sep_ids.begin(), sep_ids.end());
      want_touch_false.insert(want_touch_false.end(), touch_false_1.begin(), touch_false_1.end());
      want_touch_false.insert(want_touch_false.end(), sep_ids.begin(), sep_ids.end());
    }
    CHECK(overlap_tk.encode(touch_many, true, false) == want_touch_true);
    CHECK(overlap_tk.encode(touch_many, false, false) == want_touch_false);
  }

  // CJK/kana non-letter Unicode categories (UC_M, UC_S, UC_P, UC_OTHER) preserve exact pretokenize splits and IDs.
  {
    // U+304B (か, L) + U+3099 (combining voiced mark, M) -> grouped by P.LM
    // U+309B (゛, S) + U+30A0 (゠, P) + U+30FB (・, P) -> grouped by P.PS
    // U+3040 (unassigned, OTHER) + U+304B (か, L) -> grouped by P.X + P.LM
    // U+3040 (OTHER) before U+30FB (P) -> emitted separately
    const std::string kana_mix =
        "abc1234"
        "\xE3\x81\x8B\xE3\x82\x99"          // か + U+3099 (L + M)
        "\xE3\x82\x9B\xE3\x82\xA0\xE3\x83\xBB"  // U+309B + U+30A0 + U+30FB (S + P + P)
        "\xE3\x81\x80\xE3\x81\x8B"          // U+3040 + か (OTHER + L)
        "\xE3\x81\x80\xE3\x83\xBB"          // U+3040 + ・ (OTHER then P)
        "xyz";
    auto kp = tk.pretokenize(kana_mix);
    const std::vector<std::string> want_kp = {
        "abc",
        "123",
        "4",
        "\xE3\x81\x8B\xE3\x82\x99",
        "\xE3\x82\x9B\xE3\x82\xA0\xE3\x83\xBB",
        "\xE3\x81\x80\xE3\x81\x8B",
        "\xE3\x81\x80",
        "\xE3\x83\xBB",
        "xyz",
    };
    CHECK(kp == want_kp);
    auto k_ids = tk.encode(kana_mix, true, false);
    CHECK(tk.decode(k_ids) == kana_mix);

    // Repeat > 512 bytes (with and without invalid UTF-8) to verify cached and uncached equivalence.
    std::string kana_long;
    std::vector<int32_t> want_kana_long;
    auto nl_ids = tk.encode("\n", true, false);
    for (int r = 0; r < 20; r++) {
      kana_long += kana_mix;
      kana_long += "\n";
      want_kana_long.insert(want_kana_long.end(), k_ids.begin(), k_ids.end());
      want_kana_long.insert(want_kana_long.end(), nl_ids.begin(), nl_ids.end());
    }
    CHECK(kana_long.size() >= 512);
    CHECK(tk.encode(kana_long, true, false) == want_kana_long);
    std::string kana_inv = kana_mix + std::string("\xff\xfe", 2) + kana_mix;
    auto kana_inv_ids = tk.encode(kana_inv, true, false);
    CHECK(tk.decode(kana_inv_ids) == kana_mix + "\xEF\xBF\xBD\xEF\xBF\xBD" + kana_mix);
  }

  // Invalid UTF-8 and CJK text below and above 512 bytes, mixed with special tokens.
  {
    std::string inv_frag("你好\xff\xc3world", 13);
    std::string clean_frag = " aaaaaaaa 你好世界日本語テスト ";
    std::string short_mix = inv_frag + "<think>" + clean_frag + "</think>";
    auto short_ids = tk.encode(short_mix, true, false);
    CHECK(tk.decode(short_ids) == "你好\xEF\xBF\xBD\xEF\xBF\xBDworld<think>" + clean_frag + "</think>");

    std::string long_mix = inv_frag + "<think>";
    for (int i = 0; i < 30; i++) long_mix += clean_frag;
    long_mix += "</think><｜User｜>" + inv_frag;
    CHECK(long_mix.size() >= 512);
    auto long_ids = tk.encode(long_mix, true, false);
    // Verify fragment-by-fragment equivalence (ensures sanitized views never poison sc.cache).
    std::vector<int32_t> expected;
    tk.encode_append(inv_frag, expected, true);
    expected.push_back(tk.find_token("<think>"));
    std::string clean_block;
    for (int i = 0; i < 30; i++) clean_block += clean_frag;
    tk.encode_append(clean_block, expected, true);
    expected.push_back(tk.find_token("</think>"));
    expected.push_back(tk.find_token("<｜User｜>"));
    tk.encode_append(inv_frag, expected, true);
    CHECK(long_ids == expected);
  }

  // Cross-Tokenizer reuse on the same thread: cache must never leak between instances.
  {
    tok::VocabData vd;
    vd.model = "gpt2";
    vd.pre = "joyai-llm";
    int n_extra = 0;
    for (int b = 0; b < 256; b++) {
      bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + n_extra++);
      std::string s;
      if (cp < 0x80) s += (char)cp;
      else { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
      vd.tokens.push_back(std::move(s));
      vd.types.push_back(tok::kTokNormal);
    }
    // No merges in tk2 -> "aaaaaaaa" encodes as 8 byte tokens instead of 1 merged token.
    tok::Tokenizer tk2;
    std::string err;
    CHECK(tk2.init(std::move(vd), &err));
    std::string repeated;
    for (int i = 0; i < 80; i++) repeated += "aaaaaaaa ";
    CHECK(repeated.size() >= 512);
    auto ids1_a = tk.encode(repeated, true, false);
    auto ids2 = tk2.encode(repeated, true, false);
    auto ids1_b = tk.encode(repeated, true, false);
    CHECK(ids1_a == ids1_b);
    CHECK(ids1_a.size() != ids2.size());
    CHECK(tk.decode(ids1_a) == repeated);
    CHECK(tk2.decode(ids2) == repeated);
  }

  // Post-large-input buffer shrinking (> 16384 vec/str cap and > 1024 frags) followed by short probe.
  {
    std::string huge;
    huge.reserve(40000);
    for (int i = 0; i < 1200; i++) {
      huge += "aaaaaaaa ";
      huge += (i % 10 == 0) ? "\xff<think>" : "<think>";
    }
    auto huge_ids = tk.encode(huge, true, false);
    CHECK(!huge_ids.empty());
    const std::string probe = "def compute_total(items): return sum(x)  ";
    auto probe_ids = tk.encode(probe, false, false);
    CHECK(tk.decode(probe_ids) == probe);
  }
}

static void test_tokenizer_multithreaded_and_alloc(const tok::Tokenizer& tk) {
  // 1) Multi-threaded stress test: 16 threads encoding mixed short/long/special/invalid-UTF-8 prompts.
  struct Case {
    std::string text;
    bool parse_special;
    std::vector<int32_t> want;
  };
  std::vector<Case> cases;
  cases.push_back({"def compute_total(items): return sum(x)  ", false, {}});
  {
    std::string s;
    for (int i = 0; i < 80; i++) s += "aaaaaaaa 12345 ";
    cases.push_back({std::move(s), true, {}});
  }
  {
    std::string s;
    s.reserve(24000);
    for (int i = 0; i < 800; i++) {
      s += "aaaaaaaa 你好 ";
      if (i % 8 == 0) s += "<｜User｜>";
      if (i % 12 == 0) s += std::string("\xff<think>", 8);
    }
    cases.push_back({std::move(s), true, {}});
  }
  {
    std::string s;
    for (int i = 0; i < 100; i++) s += "<｜User｜><think>aaaaaaaa</think> ";
    cases.push_back({s, true, {}});
    cases.push_back({std::move(s), false, {}});
  }
  for (auto& c : cases) c.want = tk.encode(c.text, c.parse_special, false);

  std::atomic<int> mismatches{0};
  std::vector<std::thread> threads;
  constexpr int kThreads = 16;
  constexpr int kIters = 100;
  for (int t = 0; t < kThreads; t++) {
    threads.emplace_back([&, t]() {
      for (int it = 0; it < kIters; it++) {
        const auto& c = cases[(size_t)(t + it) % cases.size()];
        auto got = tk.encode(c.text, c.parse_special, false);
        if (got != c.want) mismatches.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& th : threads) th.join();
  CHECK_EQ(mismatches.load(), 0);

  // 2) Allocation regression check on 41 B speculative decode probes.
  const std::string probe41 = "def compute_total(items): return sum(x)  ";
  CHECK_EQ(probe41.size(), (size_t)41);
  // Warm up thread-local scratch.
  std::vector<int32_t> out;
  out.reserve(128);
  for (int i = 0; i < 8; i++) {
    out.clear();
    tk.encode_append(probe41, out, false);
  }

  constexpr int kAllocIters = 500;
  g_alloc_calls = 0;
  g_alloc_bytes = 0;
  g_track_allocs = true;
  for (int i = 0; i < kAllocIters; i++) {
    out.clear();
    tk.encode_append(probe41, out, false);
  }
  g_track_allocs = false;
  CHECK_EQ(g_alloc_calls, (uint64_t)0);
  CHECK_EQ(g_alloc_bytes, (uint64_t)0);

  // Also check Tokenizer::encode (which allocates only the returned output vector, << 35 KiB baseline).
  g_alloc_calls = 0;
  g_alloc_bytes = 0;
  g_track_allocs = true;
  for (int i = 0; i < kAllocIters; i++) {
    auto ids = tk.encode(probe41, false, false);
    if (ids.empty()) mismatches.fetch_add(1, std::memory_order_relaxed);
  }
  g_track_allocs = false;
  CHECK(g_alloc_bytes / kAllocIters <= 1024);

  // 3) Allocation regression check on repeated 200 KB encodes (diverse text and >64 special tokens).
  {
    std::string prompt200k;
    prompt200k.reserve(205000);
    uint32_t rng = 0x12345678u;
    auto next_rng = [&]() {
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      return rng;
    };
    for (int i = 0; prompt200k.size() < 200000; i++) {
      uint32_t r = next_rng();
      prompt200k.push_back(' ');
      int wlen = 3 + (int)(r % 7);
      for (int k = 0; k < wlen; k++) prompt200k.push_back((char)('a' + ((r >> (k * 3)) % 26)));
      if ((i & 7) == 0) prompt200k += " 12345";
      if ((i & 15) == 0) prompt200k += " 你好世界日本語テスト";
      if ((i % 120) == 0) prompt200k += "<｜User｜><think>aaaaaaaa</think>";
    }

    std::vector<int32_t> out200k;
    out200k.reserve(prompt200k.size());
    // Warm up thread-local scratch buffers and flat piece cache.
    for (int i = 0; i < 3; i++) {
      out200k.clear();
      tk.encode_append(prompt200k, out200k, true);
    }
    const auto want200k = out200k;
    CHECK(tk.decode(want200k) == prompt200k);

    constexpr int k200kIters = 8;
    g_alloc_calls = 0;
    g_alloc_bytes = 0;
    g_track_allocs = true;
    for (int i = 0; i < k200kIters; i++) {
      out200k.clear();
      tk.encode_append(prompt200k, out200k, true);
    }
    g_track_allocs = false;
    CHECK_EQ(g_alloc_calls, (uint64_t)0);
    CHECK_EQ(g_alloc_bytes, (uint64_t)0);
    CHECK(out200k == want200k);

    // Multi-MB input shrinks oversized scratch buffers, and subsequent warm 41 B probes still do 0 allocs.
    std::string huge1m(1100000, 'a');
    out200k.clear();
    tk.encode_append(huge1m, out200k, false);
    CHECK(tk.decode(out200k) == huge1m);
    for (int i = 0; i < 4; i++) {
      out.clear();
      tk.encode_append(probe41, out, false);
    }
    g_alloc_calls = 0;
    g_alloc_bytes = 0;
    g_track_allocs = true;
    for (int i = 0; i < 100; i++) {
      out.clear();
      tk.encode_append(probe41, out, false);
    }
    g_track_allocs = false;
    CHECK_EQ(g_alloc_calls, (uint64_t)0);
    CHECK_EQ(g_alloc_bytes, (uint64_t)0);
  }
}

class SyntheticBackend : public server::Backend {
 public:
  SyntheticBackend(const tok::Tokenizer& t, int max_ctx = 0) : t_(t), max_ctx_(max_ctx) {}
  std::string model_id() const override { return "synthetic-test"; }
  int max_context() const override { return max_ctx_; }
  void set_reply_tokens(std::vector<int32_t> toks) { reply_ = std::move(toks); }
  server::Finish generate(const std::vector<int32_t>& /*prompt*/, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    int n = 0;
    for (int32_t id : reply_) {
      if (p.max_tokens >= 0 && n >= p.max_tokens) return server::Finish::Length;
      if (!emit(id)) return server::Finish::Cancelled;
      n++;
      if (t_.is_eog(id)) return server::Finish::Stop;
    }
    if (!emit(t_.eos())) return server::Finish::Cancelled;
    return server::Finish::Stop;
  }

 private:
  const tok::Tokenizer& t_;
  int max_ctx_;
  std::vector<int32_t> reply_;
};

static void test_synthetic_http_limits_and_streaming(const tok::Tokenizer& tk) {
  // 1) max_context() == 0 -> uses cfg.max_prompt_bytes
  {
    server::EchoBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_prompt_bytes = 1024;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    int port = srv.port();

    auto chat_req = [](const std::string& content) {
      json::Value rq = json::Value::object(), msgs = json::Value::array(), m = json::Value::object();
      m.set("role", json::Value("user"));
      m.set("content", json::Value(content));
      msgs.push_back(std::move(m));
      rq.set("messages", std::move(msgs));
      rq.set("thinking_mode", json::Value("chat"));
      return rq.dump();
    };
    CHECK_EQ(http(port, "POST", "/v1/chat/completions", chat_req(std::string(2000, 'a'))).status, 413);
    CHECK_EQ(http(port, "POST", "/v1/chat/completions", chat_req("hello")).status, 200);

    json::Value cr = json::Value::object();
    cr.set("prompt", json::Value(std::string(2000, 'b')));
    CHECK_EQ(http(port, "POST", "/v1/completions", cr.dump()).status, 413);

    json::Value arr = json::Value::array();
    arr.push_back(json::Value(std::string(2000, 'c')));
    cr.set("prompt", std::move(arr));
    CHECK_EQ(http(port, "POST", "/v1/completions", cr.dump()).status, 413);

    cr.set("prompt", json::Value("short prompt"));
    CHECK_EQ(http(port, "POST", "/v1/completions", cr.dump()).status, 200);
    srv.stop();
  }

  // 2) max_context() > 0 -> uses min(max_body_bytes, max_context() * 32)
  {
    SyntheticBackend be(tk, /*max_ctx=*/16);  // 16 * 32 = 512 bytes
    be.set_reply_tokens(tk.encode("ok", true, false));
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_prompt_bytes = 4u << 20;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    int port = srv.port();

    json::Value rq = json::Value::object(), msgs = json::Value::array(), m = json::Value::object();
    m.set("role", json::Value("user"));
    m.set("content", json::Value(std::string(600, 'a')));
    msgs.push_back(std::move(m));
    rq.set("messages", std::move(msgs));
    rq.set("thinking_mode", json::Value("chat"));
    CHECK_EQ(http(port, "POST", "/v1/chat/completions", rq.dump()).status, 413);

    json::Value cr = json::Value::object();
    cr.set("prompt", json::Value(std::string(600, 'a')));
    CHECK_EQ(http(port, "POST", "/v1/completions", cr.dump()).status, 413);

    cr.set("prompt", json::Value(std::string(100, 'a')));
    CHECK_EQ(http(port, "POST", "/v1/completions", cr.dump()).status, 200);

    // Pre-stream context limit rejection (model-free): 200 'a's = 26 tokens >= 16 max_ctx (< 512 byte limit)
    {
      json::Value ov = json::Value::object(), omsgs = json::Value::array(), om = json::Value::object();
      om.set("role", json::Value("user"));
      om.set("content", json::Value(std::string(200, 'a')));
      omsgs.push_back(std::move(om));
      ov.set("messages", std::move(omsgs));
      ov.set("thinking_mode", json::Value("chat"));
      ov.set("stream", json::Value(true));
      Resp r_stream = http(port, "POST", "/v1/chat/completions", ov.dump());
      CHECK_EQ(r_stream.status, 400);
      CHECK(r_stream.headers.find("text/event-stream") == std::string::npos);
      CHECK(r_stream.headers.find("application/json") != std::string::npos);
      std::string emsg = json::parse_or_null(r_stream.body)["error"]["message"].as_string();
      CHECK(emsg.find("exceeds maximum context length") != std::string::npos);
      CHECK(emsg.find("16") != std::string::npos);

      ov.set("stream", json::Value(false));
      Resp r_nostream = http(port, "POST", "/v1/chat/completions", ov.dump());
      CHECK_EQ(r_nostream.status, 400);
      CHECK(json::parse_or_null(r_nostream.body)["error"]["message"].as_string().find("exceeds maximum context length") !=
            std::string::npos);

      json::Value cov = json::Value::object();
      cov.set("prompt", json::Value(std::string(200, 'a')));
      cov.set("stream", json::Value(true));
      Resp rc = http(port, "POST", "/v1/completions", cov.dump());
      CHECK_EQ(rc.status, 400);
      CHECK(rc.headers.find("text/event-stream") == std::string::npos);
      CHECK(json::parse_or_null(rc.body)["error"]["message"].as_string().find("exceeds maximum context length") !=
            std::string::npos);
    }
    srv.stop();
  }

  // 3) Linear streaming scans + reasoning/tool-call cursor clamping
  {
    SyntheticBackend be(tk, /*max_ctx=*/0);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.default_max_tokens = 32768;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    int port = srv.port();

    auto stream_chat = [&](const std::string& thinking_mode, std::string& out_content, std::string& out_reasoning,
                           std::string& out_fin, std::string& out_tool_name) {
      json::Value rq = json::Value::object(), msgs = json::Value::array(), m = json::Value::object();
      m.set("role", json::Value("user"));
      m.set("content", json::Value("go"));
      msgs.push_back(std::move(m));
      rq.set("messages", std::move(msgs));
      rq.set("thinking_mode", json::Value(thinking_mode));
      rq.set("stream", json::Value(true));
      Resp r = http(port, "POST", "/v1/chat/completions", rq.dump());
      CHECK_EQ(r.status, 200);
      bool done = false;
      auto ev = sse_events(r.body, &done);
      CHECK(done);
      out_content.clear();
      out_reasoning.clear();
      out_fin.clear();
      out_tool_name.clear();
      for (const auto& e : ev) {
        const json::Value& ch = e["choices"][0];
        const json::Value& d = ch["delta"];
        out_content += d["content"].as_string();
        out_reasoning += d["reasoning_content"].as_string();
        if (d["tool_calls"].is_array() && d["tool_calls"].size() > 0)
          out_tool_name = d["tool_calls"][0]["function"]["name"].as_string();
        if (ch["finish_reason"].is_string()) out_fin = ch["finish_reason"].str();
      }
    };

    // Case A: Long streamed reply (8000 single-byte tokens)
    int32_t tok_x = tk.find_token("x");
    CHECK(tok_x >= 0);
    be.set_reply_tokens(std::vector<int32_t>(8000, tok_x));
    std::string content, reasoning, fin, tool_name;
    stream_chat("chat", content, reasoning, fin, tool_name);
    CHECK_EQ(content.size(), (size_t)8000);
    CHECK(content == std::string(8000, 'x'));
    CHECK(fin == "stop");

    // Case B: Tool-call marker inside reasoning before </think> must NOT trigger phase 2
    std::string r_text = "thought\n\n<｜DSML｜ calls>\nmore</think>real answer";
    be.set_reply_tokens(tk.encode(r_text, true, false));
    stream_chat("thinking", content, reasoning, fin, tool_name);
    CHECK(reasoning == "thought\n\n<｜DSML｜ calls>\nmore");
    CHECK(content == "real answer");
    CHECK(tool_name.empty());
    CHECK(fin == "stop");

    // Case C: Real tool-call marker after a long content prefix triggers phase 2
    std::string prefix(2048, 'y');
    std::string tc_reply =
        prefix +
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"q\" "
        "string=\"true\">hi</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    be.set_reply_tokens(tk.encode(tc_reply, true, false));
    stream_chat("chat", content, reasoning, fin, tool_name);
    CHECK(content == prefix);
    CHECK(tool_name == "lookup");
    CHECK(fin == "tool_calls");

    srv.stop();
  }
}

static void test_read_gguf_vocab_synth() {
  const std::string path = "/tmp/macseek_test_tok_vocab_" + std::to_string(getpid()) + ".gguf";
  auto write_file = [&](const std::vector<uint8_t>& b) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write((const char*)b.data(), (std::streamsize)b.size());
  };
  auto put_raw = [](std::vector<uint8_t>& b, const void* p, size_t n) {
    const auto* u = (const uint8_t*)p;
    b.insert(b.end(), u, u + n);
  };
  auto put_u32 = [&](std::vector<uint8_t>& b, uint32_t v) { put_raw(b, &v, 4); };
  auto put_u64 = [&](std::vector<uint8_t>& b, uint64_t v) { put_raw(b, &v, 8); };
  auto put_str = [&](std::vector<uint8_t>& b, const std::string& s) {
    put_u64(b, s.size());
    put_raw(b, s.data(), s.size());
  };

  // Valid GGUF with a nested array before tokenizer.* keys
  {
    std::vector<uint8_t> b;
    put_raw(b, "GGUF", 4);
    put_u32(b, 3);
    put_u64(b, 0);
    put_u64(b, 6);
    // nested array key (must be skipped cleanly)
    put_str(b, "extra.nested");
    put_u32(b, 9);   // ARR
    put_u32(b, 9);   // ARR of ARR
    put_u64(b, 1);
    put_u32(b, 8);   // ARR of STR
    put_u64(b, 2);
    put_str(b, "x");
    put_str(b, "y");
    // tokenizer.ggml.model
    put_str(b, "tokenizer.ggml.model");
    put_u32(b, 8);
    put_str(b, "gpt2");
    // tokenizer.ggml.pre
    put_str(b, "tokenizer.ggml.pre");
    put_u32(b, 8);
    put_str(b, "joyai-llm");
    // tokenizer.ggml.tokens
    put_str(b, "tokenizer.ggml.tokens");
    put_u32(b, 9);
    put_u32(b, 8);
    put_u64(b, 2);
    put_str(b, "a");
    put_str(b, "b");
    // tokenizer.ggml.token_type
    put_str(b, "tokenizer.ggml.token_type");
    put_u32(b, 9);
    put_u32(b, 5);  // I32
    put_u64(b, 2);
    put_u32(b, 1);
    put_u32(b, 3);
    // tokenizer.ggml.add_bos_token
    put_str(b, "tokenizer.ggml.add_bos_token");
    put_u32(b, 7);  // BOOL
    uint8_t one = 1;
    put_raw(b, &one, 1);
    write_file(b);

    tok::VocabData vd;
    std::string err;
    CHECK(tok::read_gguf_vocab(path, vd, &err));
    CHECK_EQ(vd.model, std::string("gpt2"));
    CHECK_EQ(vd.pre, std::string("joyai-llm"));
    CHECK_EQ(vd.tokens.size(), (size_t)2);
    CHECK_EQ(vd.types.size(), (size_t)2);
    CHECK_EQ(vd.types[1], (int32_t)3);
    CHECK(vd.add_bos);
  }

  // Valid GGUF missing tokenizer.ggml.tokens -> returns false with err
  {
    std::vector<uint8_t> b;
    put_raw(b, "GGUF", 4);
    put_u32(b, 3);
    put_u64(b, 0);
    put_u64(b, 1);
    put_str(b, "tokenizer.ggml.model");
    put_u32(b, 8);
    put_str(b, "gpt2");
    write_file(b);
    tok::VocabData vd;
    std::string err;
    CHECK(!tok::read_gguf_vocab(path, vd, &err));
    CHECK(!err.empty());
  }

  unlink(path.c_str());

  // Missing file -> returns false with err
  {
    tok::VocabData vd;
    std::string err;
    CHECK(!tok::read_gguf_vocab(path, vd, &err));
    CHECK(!err.empty());
  }
}

static void test_http_security_guards(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.cors_origins = {"https://allowed.example"};
  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  const int port = srv.port();
  CHECK(port > 0);

  auto raw_req = [&](const std::string& raw) {
    Resp r;
    int fd = connect_to(port);
    if (fd < 0) return r;
    server::send_all(fd, raw.data(), raw.size());
    std::string buf;
    read_resp(fd, buf, r);
    close(fd);
    return r;
  };

  // Loopback Host validation & duplicate Host rejection
  CHECK_EQ(raw_req("GET /health HTTP/1.1\r\nHost: evil.example:8080\r\nConnection: close\r\n\r\n").status, 403);
  CHECK_EQ(raw_req("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").status, 400);
  CHECK_EQ(raw_req("GET /health HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\nConnection: close\r\n\r\n").status, 200);
  CHECK_EQ(raw_req("GET /health HTTP/1.1\r\nHost: localhost:" + std::to_string(port) + "\r\nConnection: close\r\n\r\n").status, 200);

  // Content-Type validation on JSON POST routes
  const std::pair<std::string, std::string> routes[] = {
      {"/v1/tokenize", R"({"content":"hi"})"},
      {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"thinking_mode":"chat","stream":false})"},
      {"/v1/completions", R"({"prompt":"hi","stream":false})"},
  };
  for (const auto& [path, body] : routes) {
    CHECK_EQ(raw_req("POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: text/plain\r\n"
                     "Connection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body).status, 415);
    CHECK_EQ(raw_req("POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                     "Connection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body).status, 415);
    CHECK_EQ(raw_req("POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json; charset=utf-8\r\n"
                     "Connection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body).status, 200);
    // Disallowed Origin -> 403
    CHECK_EQ(raw_req("POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                     "Origin: https://evil.example\r\nConnection: close\r\nContent-Length: " +
                     std::to_string(body.size()) + "\r\n\r\n" + body).status, 403);
    // Same-origin Origin -> 200
    CHECK_EQ(raw_req("POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                     "\r\nContent-Type: application/json\r\nOrigin: http://127.0.0.1:" + std::to_string(port) +
                     "\r\nConnection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body).status, 200);
  }
  srv.stop();
}

static void test_tokenizer_special_id_bounds() {
  const tok::VocabData base = make_test_vocab();
  const int32_t n = (int32_t)base.tokens.size();
  CHECK(n > 0);

  // Valid: -1 (unset) for all three, and valid in-range IDs (0 and n - 1)
  {
    tok::VocabData vd = base;
    vd.bos = -1;
    vd.eos = -1;
    vd.pad = -1;
    tok::Tokenizer tk;
    std::string err;
    CHECK(tk.init(std::move(vd), &err));
  }
  {
    tok::VocabData vd = base;
    vd.bos = 0;
    vd.eos = n - 1;
    vd.pad = 1;
    tok::Tokenizer tk;
    std::string err;
    CHECK(tk.init(std::move(vd), &err));
  }

  // Invalid: < -1 or >= vocab size for bos, eos, and pad
  const int32_t bad_ids[] = {-2, INT32_MIN, n, n + 100};
  for (int32_t bad : bad_ids) {
    {
      tok::VocabData vd = base;
      vd.bos = bad;
      tok::Tokenizer tk;
      std::string err;
      CHECK(!tk.init(std::move(vd), &err));
      CHECK(err.find("bos") != std::string::npos);
    }
    {
      tok::VocabData vd = base;
      vd.eos = bad;
      tok::Tokenizer tk;
      std::string err;
      CHECK(!tk.init(std::move(vd), &err));
      CHECK(err.find("eos") != std::string::npos);
    }
    {
      tok::VocabData vd = base;
      vd.pad = bad;
      tok::Tokenizer tk;
      std::string err;
      CHECK(!tk.init(std::move(vd), &err));
      CHECK(err.find("pad") != std::string::npos);
    }
  }
}

static void test_tokenizer_token_table_and_merges() {
  // 1. Default-constructed (uninitialized) Tokenizer: find_token() returns -1 safely
  {
    tok::Tokenizer empty_tk;
    CHECK_EQ(empty_tk.find_token("a"), -1);
    CHECK_EQ(empty_tk.find_token(""), -1);
    CHECK_EQ(empty_tk.find_token("<think>"), -1);
  }

  // 2. Zero-token vocab fails cleanly and find_token() stays safe
  {
    tok::VocabData vd;
    vd.model = "gpt2";
    vd.pre = "joyai-llm";
    tok::Tokenizer tk;
    std::string err;
    CHECK(!tk.init(std::move(vd), &err));
    CHECK(err.find("byte token") != std::string::npos);
    CHECK_EQ(tk.find_token("a"), -1);
    CHECK_EQ(tk.find_token(""), -1);
  }

  const tok::VocabData base = make_test_vocab();

  // 3. Duplicate tokens preserve first-wins for find_token() and merges, plus long (>64B) merge buffer growth
  {
    tok::VocabData vd = base;
    int32_t id_ab_first = (int32_t)vd.tokens.size();
    vd.tokens.push_back("ab");
    vd.types.push_back(tok::kTokNormal);
    vd.tokens.push_back("ab");  // duplicate
    vd.types.push_back(tok::kTokNormal);
    vd.tokens.push_back("a");   // duplicate of byte token 'a'
    vd.types.push_back(tok::kTokNormal);
    vd.tokens.push_back("b");   // duplicate of byte token 'b'
    vd.types.push_back(tok::kTokNormal);

    // Long merge (> 64 bytes) to exercise scratch buffer growth
    std::string long_a(40, 'x');
    std::string long_b(40, 'y');
    std::string long_ab = long_a + long_b;
    vd.tokens.push_back(long_a);
    vd.types.push_back(tok::kTokNormal);
    vd.tokens.push_back(long_b);
    vd.types.push_back(tok::kTokNormal);
    int32_t id_long_ab = (int32_t)vd.tokens.size();
    vd.tokens.push_back(long_ab);
    vd.types.push_back(tok::kTokNormal);

    vd.merges.push_back("a b");
    vd.merges.push_back(long_a + " " + long_b);

    tok::Tokenizer tk;
    std::string err;
    CHECK(tk.init(std::move(vd), &err));
    CHECK_EQ(tk.find_token("ab"), id_ab_first);
    CHECK_EQ(tk.find_token("a"), (int32_t)'a');
    CHECK_EQ(tk.find_token("b"), (int32_t)'b');
    CHECK_EQ(tk.find_token(long_ab), id_long_ab);

    // Merge uses first-wins IDs for a, b, and ab
    auto ids = tk.encode("ab");
    CHECK_EQ(ids.size(), (size_t)1);
    CHECK_EQ(ids[0], id_ab_first);

    // find_token() misses
    CHECK_EQ(tk.find_token("nonexistent_token"), -1);
    CHECK_EQ(tk.find_token(""), -1);
    CHECK_EQ(tk.find_token("abc"), -1);
    CHECK_EQ(tk.find_token("<think"), -1);
  }

  // 4. Missing byte token fails init()
  {
    tok::VocabData vd = base;
    vd.tokens[(size_t)'z'] = "replaced_z";
    tok::Tokenizer tk;
    std::string err;
    CHECK(!tk.init(std::move(vd), &err));
    CHECK(err.find("byte token") != std::string::npos);
  }

  // 5. Malformed and missing merges report exact bad count
  {
    tok::VocabData vd = base;
    vd.tokens.push_back("ab");
    vd.types.push_back(tok::kTokNormal);
    vd.merges = {
        "a b",            // valid
        "nospace",        // bad #1: no space
        " leadingspace",  // bad #2: space only at index 0 (find(' ', 1) == npos)
        "missing_a b",    // bad #3: left token missing
        "a missing_b",    // bad #4: right token missing
        "a c",            // bad #5: merged token "ac" missing
    };
    tok::Tokenizer tk;
    std::string err;
    CHECK(!tk.init(std::move(vd), &err));
    CHECK(err.find("5 merges reference tokens missing") != std::string::npos);
  }

  // 6. Re-initializing an existing Tokenizer resets TokenTable cleanly (including on failed re-init)
  {
    tok::Tokenizer tk;
    std::string err;

    tok::VocabData v1 = base;
    int32_t id_v1 = (int32_t)v1.tokens.size();
    v1.tokens.push_back("only_in_v1");
    v1.types.push_back(tok::kTokNormal);
    CHECK(tk.init(std::move(v1), &err));
    CHECK_EQ(tk.find_token("only_in_v1"), id_v1);
    CHECK_EQ(tk.find_token("only_in_v2"), -1);

    tok::VocabData v2 = base;
    int32_t id_v2 = (int32_t)v2.tokens.size();
    v2.tokens.push_back("only_in_v2");
    v2.types.push_back(tok::kTokNormal);
    CHECK(tk.init(std::move(v2), &err));
    CHECK_EQ(tk.find_token("only_in_v1"), -1);
    CHECK_EQ(tk.find_token("only_in_v2"), id_v2);

    // Failed re-init with empty vocab must clear stale TokenTable slots
    tok::VocabData bad_v;
    bad_v.model = "unsupported";
    bad_v.pre = "joyai-llm";
    CHECK(!tk.init(std::move(bad_v), &err));
    CHECK_EQ(tk.find_token("only_in_v2"), -1);
    CHECK_EQ(tk.find_token("a"), -1);
  }
}

int main() {
  test_json();
  test_chat_vectors();
  test_chat_leading_system_turns();
  test_chat_misc();
  test_chat_move_and_alloc();
  test_chat_image_and_sort_hardening();
  test_server_tokenize();
  test_server_hardening();
  test_gguf_vocab_hardening();
  test_server_validation();
  test_read_gguf_vocab_synth();
  test_tokenizer_special_id_bounds();
  test_tokenizer_token_table_and_merges();
  if (auto syn = make_synthetic_tokenizer()) {
    test_server_async_sse(*syn);
    test_synthetic_bpe_and_cache(*syn);
    test_tokenizer_multithreaded_and_alloc(*syn);
    test_synthetic_http_limits_and_streaming(*syn);
    test_http_security_guards(*syn);
  }
  std::string path = tok::default_gguf_path(), err;
  Timer t;
  auto tk = tok::Tokenizer::load_from_gguf(path, &err);
  if (!tk) {
    fprintf(stderr, "SKIP tokenizer tests: %s\n", err.c_str());
  } else {
    fprintf(stderr, "  tokenizer load: %.1f ms\n", t.ms());
    test_tokenizer_basics(*tk);
    test_tokenizer_oracle(*tk);
    test_stream_decoder(*tk);
    test_speed(*tk);
    test_server(*tk);
  }
  fprintf(stderr, "test_tok: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
