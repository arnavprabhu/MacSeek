// CPU guardrail tests for memguard arena sizing across 64, 96, 128, and 192 GiB profiles
// and 0.00 MB swap-growth invariants.
#include "store/experts.hpp"
#include "store/memguard.hpp"

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace ms::detail {
bool parse_meminfo_kb(std::string_view line, std::string_view key, uint64_t& kb);
}  // namespace ms::detail

static int g_fails = 0;
#define CHECK(cond, ...)                                                                        \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      g_fails++;                                                                                \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                      \
      fprintf(stderr, __VA_ARGS__);                                                             \
      fprintf(stderr, "\n");                                                                    \
    }                                                                                           \
  } while (0)

static constexpr uint64_t GiB(double x) { return (uint64_t)(x * 1073741824.0); }
static constexpr uint64_t MiB(uint64_t x) { return x << 20; }

static ms::MemStatus make_profile(uint64_t total_gib, uint64_t avail_gib, uint64_t self_footprint_gib,
                                  uint64_t swap_used = 0) {
  ms::MemStatus m;
  m.total = total_gib << 30;
  m.available = avail_gib << 30;
  m.free = (avail_gib / 2) << 30;
  m.inactive = m.available - m.free;
  m.self_rss = self_footprint_gib << 30;
  m.self_footprint = self_footprint_gib << 30;
  m.swap_total = 16ull << 30;
  m.swap_used = swap_used;
  return m;
}

static void test_memory_profiles() {
  // Production defaults from src/model/ds41.mm:
  // planned = 2.0 GiB, headroom = 3.0 GiB, default cap = 45.5 GiB, default GPU budget = 60.0 GiB.
  const uint64_t planned = GiB(2.0);
  const uint64_t headroom = GiB(3.0);
  const uint64_t default_cap = GiB(45.5);
  const uint64_t gpu_budget_64 = GiB(60.0);

  // 1) 64 GiB Mac (e.g. M5 Pro 64 GiB): 52 GiB available, 12 GiB resident weights footprint.
  //    Available allows 52 - 3 - 2 = 47 GiB, clamped by default_cap (45.5 GiB) and GPU budget (60 - 12 - 2 = 46 GiB) -> 45.5 GiB.
  {
    auto m64 = make_profile(64, 52, 12);
    uint64_t arena = ms::recommend_arena_bytes_for(m64, planned, headroom, default_cap, gpu_budget_64);
    CHECK(arena == default_cap, "64 GiB normal: got %.2f GiB, expected 45.50 GiB", arena / 1073741824.0);

    // Under tighter OS pressure (46 GiB available): 46 - 3 - 2 = 41 GiB (< 45.5 GiB cap).
    auto m64_tight = make_profile(64, 46, 12);
    uint64_t arena_tight = ms::recommend_arena_bytes_for(m64_tight, planned, headroom, default_cap, gpu_budget_64);
    CHECK(arena_tight == GiB(41.0), "64 GiB tight: got %.2f GiB, expected 41.00 GiB", arena_tight / 1073741824.0);

    // Constrained by GPU budget (self_footprint = 16 GiB -> budget left = 60 - 16 - 2 = 42 GiB).
    auto m64_gpu = make_profile(64, 54, 16);
    uint64_t arena_gpu = ms::recommend_arena_bytes_for(m64_gpu, planned, headroom, default_cap, gpu_budget_64);
    CHECK(arena_gpu == GiB(42.0), "64 GiB gpu-budget bound: got %.2f GiB, expected 42.00 GiB", arena_gpu / 1073741824.0);
  }

  // 2) 96 GiB Mac: 80 GiB available, 12 GiB resident footprint.
  //    With default 45.5 GiB cap -> 45.5 GiB. With raised cap/budget (84 GiB) -> 70 GiB (gpu budget 84 - 12 - 2 = 70 GiB).
  {
    auto m96 = make_profile(96, 80, 12);
    uint64_t arena_def = ms::recommend_arena_bytes_for(m96, planned, headroom, default_cap, gpu_budget_64);
    CHECK(arena_def == default_cap, "96 GiB default cap: got %.2f GiB, expected 45.50 GiB", arena_def / 1073741824.0);

    uint64_t arena_uncapped = ms::recommend_arena_bytes_for(m96, planned, headroom, ~0ull, 0);
    CHECK(arena_uncapped == GiB(75.0), "96 GiB uncapped: got %.2f GiB, expected 75.00 GiB", arena_uncapped / 1073741824.0);

    uint64_t arena_96_budget = ms::recommend_arena_bytes_for(m96, planned, headroom, ~0ull, GiB(84.0));
    CHECK(arena_96_budget == GiB(70.0), "96 GiB 84G budget: got %.2f GiB, expected 70.00 GiB", arena_96_budget / 1073741824.0);
  }

  // 3) 128 GiB Mac: 110 GiB available, 12 GiB resident footprint.
  {
    auto m128 = make_profile(128, 110, 12);
    uint64_t arena_def = ms::recommend_arena_bytes_for(m128, planned, headroom, default_cap, gpu_budget_64);
    CHECK(arena_def == default_cap, "128 GiB default cap: got %.2f GiB, expected 45.50 GiB", arena_def / 1073741824.0);

    uint64_t arena_uncapped = ms::recommend_arena_bytes_for(m128, planned, headroom, ~0ull, 0);
    CHECK(arena_uncapped == GiB(105.0), "128 GiB uncapped: got %.2f GiB, expected 105.00 GiB", arena_uncapped / 1073741824.0);

    uint64_t arena_128_budget = ms::recommend_arena_bytes_for(m128, planned, headroom, ~0ull, GiB(112.0));
    CHECK(arena_128_budget == GiB(98.0), "128 GiB 112G budget: got %.2f GiB, expected 98.00 GiB", arena_128_budget / 1073741824.0);
  }

  // 4) 192 GiB Mac Studio/Ultra: 172 GiB available, 12 GiB resident footprint.
  {
    auto m192 = make_profile(192, 172, 12);
    uint64_t arena_def = ms::recommend_arena_bytes_for(m192, planned, headroom, default_cap, gpu_budget_64);
    CHECK(arena_def == default_cap, "192 GiB default cap: got %.2f GiB, expected 45.50 GiB", arena_def / 1073741824.0);

    uint64_t arena_uncapped = ms::recommend_arena_bytes_for(m192, planned, headroom, ~0ull, 0);
    CHECK(arena_uncapped == GiB(167.0), "192 GiB uncapped: got %.2f GiB, expected 167.00 GiB", arena_uncapped / 1073741824.0);

    uint64_t arena_192_budget = ms::recommend_arena_bytes_for(m192, planned, headroom, ~0ull, GiB(176.0));
    CHECK(arena_192_budget == GiB(162.0), "192 GiB 176G budget: got %.2f GiB, expected 162.00 GiB", arena_192_budget / 1073741824.0);
  }

  // 5) Underflow / zero-headroom / exhausted GPU budget guardrails (never wrap around).
  {
    auto m_low = make_profile(64, 4, 12);
    CHECK(ms::recommend_arena_bytes_for(m_low, planned, headroom, default_cap, gpu_budget_64) == 0,
          "available < headroom+planned must return 0");

    auto m_exact = make_profile(64, 5, 12);
    CHECK(ms::recommend_arena_bytes_for(m_exact, planned, headroom, default_cap, gpu_budget_64) == 0,
          "available == headroom+planned must return 0");

    auto m_gpu_full = make_profile(64, 50, 59);
    CHECK(ms::recommend_arena_bytes_for(m_gpu_full, planned, headroom, default_cap, gpu_budget_64) == 0,
          "self_footprint + planned >= gpu_budget must return 0");

    // Extreme uint64 overflow test on headroom + planned
    CHECK(ms::recommend_arena_bytes_for(m_low, ~0ull - 10, 100, default_cap, 0) == 0,
          "headroom + planned uint64 overflow must saturate to 0");
  }
}

static void test_swap_grew_invariants() {
  ms::MemStatus before = make_profile(64, 50, 10, 0);
  ms::MemStatus same = make_profile(64, 48, 12, 0);
  ms::MemStatus plus_1b = make_profile(64, 48, 12, 1);
  ms::MemStatus plus_1mb = make_profile(64, 48, 12, MiB(1));
  ms::MemStatus plus_64mb = make_profile(64, 48, 12, MiB(64));
  ms::MemStatus plus_64mb_1b = make_profile(64, 48, 12, MiB(64) + 1);

  // Strict 0.00 MB swap-growth invariant (slack == 0):
  CHECK(!ms::swap_grew(before, same, 0), "0.00 MB swap growth must not trigger");
  CHECK(ms::swap_grew(before, plus_1b, 0), "+1 byte swap growth must trigger with slack=0");
  CHECK(ms::swap_grew(before, plus_1mb, 0), "+1 MiB swap growth must trigger with slack=0");

  // Default 64 MiB slack boundary:
  CHECK(!ms::swap_grew(before, same), "0 growth with default slack must be false");
  CHECK(!ms::swap_grew(before, plus_64mb), "exact 64 MiB boundary must be false");
  CHECK(ms::swap_grew(before, plus_64mb_1b), "64 MiB + 1 B must trigger default slack");

  // Swap shrinking (before > after) must never wrap or false-trigger:
  CHECK(!ms::swap_grew(plus_64mb, before, 0), "decreasing swap must be false (slack=0)");
  CHECK(!ms::swap_grew(plus_64mb, before), "decreasing swap must be false (default slack)");
}

static void test_live_mem_status() {
  ms::MemStatus m = ms::mem_status();
  std::string s = m.str();
  CHECK(!s.empty() && s.find("GiB") != std::string::npos, "MemStatus::str() formatting: %s", s.c_str());
  CHECK(m.total > 0, "live mem_status().total > 0");
  CHECK(m.available <= m.total, "live mem_status().available <= total");
  // Smoke-check live recommend_arena_bytes() wrapper does not crash or exceed cap.
  const uint64_t cap = GiB(1.0);
  uint64_t r = ms::recommend_arena_bytes(0, 0, cap);
  CHECK(r <= cap, "live recommend_arena_bytes <= cap");
  printf("test_memguard_arena: live host: %s\n", s.c_str());
}

static void test_arena_remainder_partitioning() {
  // 40-layer, 384-expert MXFP4-T4 single-class layout: 18 MiB/slot, per_layer_bytes = 720 MiB.
  constexpr int kLayers = 40;
  constexpr int kExperts = 384;
  constexpr uint64_t kSlotBytes = MiB(18);
  constexpr uint64_t kPerLayerBytes = kSlotBytes * kLayers;  // 720 MiB
  constexpr int kMaxSlots = kLayers * kExperts;              // 15,360 slots

  auto make_mxfp4_classes = []() {
    ms::ExpertClassInfo ci;
    ci.slot_bytes = kSlotBytes;
    ci.region[0] = ci.region[1] = ci.region[2] = MiB(6);
    ci.n_slots = 0;
    for (int l = 0; l < kLayers; l++) ci.layers.push_back(l);
    return std::vector<ms::ExpertClassInfo>{ci};
  };

  struct Case {
    const char* name;
    uint64_t arena_bytes;
    int expected_floor_slots;
    int expected_extra_slots;
  };
  const Case cases[] = {
      {"64 GB stock (36 GiB)", GiB(36.0), 51 * 40, 8},     // 36,864 MiB -> 51*720 + 144 MiB (+8 slots = 144 MiB)
      {"64 GB tuned (45.5 GiB)", GiB(45.5), 64 * 40, 28},  // 46,592 MiB -> 64*720 + 512 MiB (+28 slots = 504 MiB)
      {"96 GB stock (60 GiB)", GiB(60.0), 85 * 40, 13},    // 61,440 MiB -> 85*720 + 240 MiB (+13 slots = 234 MiB)
      {"128 GB stock (84 GiB)", GiB(84.0), 119 * 40, 18},  // 86,016 MiB -> 119*720 + 336 MiB (+18 slots = 324 MiB)
      {"192 GB stock (132 GiB)", GiB(132.0), 187 * 40, 29}, // 135,168 MiB -> 187*720 + 528 MiB (+29 slots = 522 MiB)
      {"divisor boundary (65*720 MiB - 1 B)", 65ull * kPerLayerBytes - 1ull, 64 * 40, 39},  // +39 slots = 702 MiB
  };

  for (const auto& c : cases) {
    // 1) Remainder enabled (default MACSEEK_ARENA_REMAINDER=1)
    auto cls_rem = make_mxfp4_classes();
    ms::partition_arena_equal_split(cls_rem, kExperts, c.arena_bytes, true);
    const int want_total = c.expected_floor_slots + c.expected_extra_slots;
    CHECK(cls_rem[0].n_slots == want_total, "%s: got %d slots, expected %d (+%d remainder)",
          c.name, cls_rem[0].n_slots, want_total, c.expected_extra_slots);
    const uint64_t used = (uint64_t)cls_rem[0].n_slots * kSlotBytes;
    CHECK(used <= c.arena_bytes, "%s: used %llu > arena %llu", c.name, (unsigned long long)used,
          (unsigned long long)c.arena_bytes);
    CHECK(c.arena_bytes - used < kSlotBytes, "%s: leftover %llu >= 1 slot", c.name,
          (unsigned long long)(c.arena_bytes - used));
    CHECK(cls_rem[0].n_slots <= kMaxSlots, "%s: n_slots %d > max %d", c.name, cls_rem[0].n_slots, kMaxSlots);

    // 2) Rollback (MACSEEK_ARENA_REMAINDER=0)
    auto cls_floor = make_mxfp4_classes();
    ms::partition_arena_equal_split(cls_floor, kExperts, c.arena_bytes, false);
    CHECK(cls_floor[0].n_slots == c.expected_floor_slots, "%s rollback: got %d slots, expected %d",
          c.name, cls_floor[0].n_slots, c.expected_floor_slots);
  }

  // Never exceed NE * layers even when arena_bytes > 100% model working set.
  {
    auto cls = make_mxfp4_classes();
    const uint64_t huge_arena = (uint64_t)kMaxSlots * kSlotBytes + GiB(10.0);
    ms::partition_arena_equal_split(cls, kExperts, huge_arena, true);
    CHECK(cls[0].n_slots == kMaxSlots, "full-residency cap: got %d, expected %d", cls[0].n_slots, kMaxSlots);
  }

  // Multi-class equal split (3 classes like UD-IQ1_S: 20/14/6 layers): distributes remainder cleanly
  // without exceeding arena_bytes or per-class NE * layers caps.
  {
    std::vector<ms::ExpertClassInfo> cls(3);
    cls[0].slot_bytes = 7274496ull;  // ~6.94 MiB
    cls[1].slot_bytes = 8044544ull;  // ~7.67 MiB
    cls[2].slot_bytes = 9601024ull;  // ~9.16 MiB
    for (int l = 0; l < 20; l++) cls[0].layers.push_back(l);
    for (int l = 20; l < 34; l++) cls[1].layers.push_back(l);
    for (int l = 34; l < 40; l++) cls[2].layers.push_back(l);

    auto cls_floor = cls;
    const uint64_t arena = GiB(45.5);
    ms::partition_arena_equal_split(cls_floor, kExperts, arena, false);
    ms::partition_arena_equal_split(cls, kExperts, arena, true);

    uint64_t used_floor = 0, used_rem = 0;
    int slots_floor = 0, slots_rem = 0;
    for (int i = 0; i < 3; i++) {
      const int cap = kExperts * (int)cls[i].layers.size();
      CHECK(cls[i].n_slots >= cls_floor[i].n_slots, "multi-class %d shrank", i);
      CHECK(cls[i].n_slots <= cap, "multi-class %d exceeded cap %d", i, cap);
      used_floor += (uint64_t)cls_floor[i].n_slots * cls[i].slot_bytes;
      used_rem += (uint64_t)cls[i].n_slots * cls[i].slot_bytes;
      slots_floor += cls_floor[i].n_slots;
      slots_rem += cls[i].n_slots;
    }
    CHECK(used_rem <= arena, "multi-class used_rem %llu > arena %llu", (unsigned long long)used_rem,
          (unsigned long long)arena);
    CHECK(slots_rem > slots_floor, "multi-class remainder should recover slots (%d vs %d)", slots_rem, slots_floor);
    CHECK(arena - used_rem < cls[0].slot_bytes, "multi-class leftover %llu >= smallest slot %llu",
          (unsigned long long)(arena - used_rem), (unsigned long long)cls[0].slot_bytes);
  }
}

static void test_parse_meminfo_kb() {
  uint64_t kb = 0;

  // Standard /proc/meminfo formatting with spaces and kB suffix.
  CHECK(ms::detail::parse_meminfo_kb("MemTotal:       16384000 kB", "MemTotal:", kb) && kb == 16384000ull,
        "MemTotal standard line");
  CHECK(ms::detail::parse_meminfo_kb("MemAvailable:\t\t8901234\tkB", "MemAvailable:", kb) && kb == 8901234ull,
        "MemAvailable tab-separated line");
  CHECK(ms::detail::parse_meminfo_kb("SwapTotal:             0 kB", "SwapTotal:", kb) && kb == 0ull,
        "SwapTotal zero value");

  // Missing kB suffix and trailing CR are accepted.
  CHECK(ms::detail::parse_meminfo_kb("Cached: 4096", "Cached:", kb) && kb == 4096ull,
        "Cached without kB suffix");
  CHECK(ms::detail::parse_meminfo_kb("Active: 2048\r", "Active:", kb) && kb == 2048ull,
        "Active with trailing CR");

  // Boundary uint64_t max parses cleanly.
  CHECK(ms::detail::parse_meminfo_kb("MemFree: 18446744073709551615 kB", "MemFree:", kb) &&
            kb == std::numeric_limits<uint64_t>::max(),
        "MemFree uint64_t max");

  // Malformed / overflowing / mismatched inputs must fail and leave kb untouched.
  const uint64_t sentinel = 0xdeadbeefull;
  kb = sentinel;
  CHECK(!ms::detail::parse_meminfo_kb("MemTotal: 18446744073709551616 kB", "MemTotal:", kb) && kb == sentinel,
        "uint64_t overflow must fail without mutating kb");
  CHECK(!ms::detail::parse_meminfo_kb("MemTotal: 99999999999999999999999999 kB", "MemTotal:", kb) && kb == sentinel,
        "huge overflow must fail without mutating kb");
  CHECK(!ms::detail::parse_meminfo_kb("MemTotal: -100 kB", "MemTotal:", kb) && kb == sentinel,
        "negative value must fail");
  CHECK(!ms::detail::parse_meminfo_kb("MemTotal: abc kB", "MemTotal:", kb) && kb == sentinel,
        "non-numeric value must fail");
  CHECK(!ms::detail::parse_meminfo_kb("MemTotal:    ", "MemTotal:", kb) && kb == sentinel,
        "empty value must fail");
  CHECK(!ms::detail::parse_meminfo_kb("MemTotal: 1234abc", "MemTotal:", kb) && kb == sentinel,
        "trailing non-whitespace garbage must fail");
  CHECK(!ms::detail::parse_meminfo_kb("MemFree: 1024 kB", "MemTotal:", kb) && kb == sentinel,
        "wrong key prefix must fail");
  CHECK(!ms::detail::parse_meminfo_kb("", "MemTotal:", kb) && kb == sentinel,
        "empty line must fail");
}

static void test_tile_override_parsers() {
  // Mirrors the anonymous-namespace std::from_chars helpers in src/kernels/quant.mm
  // (quant.mm requires macOS Metal headers and is not built on Linux CPU targets).
  auto skip_ws = [](std::string_view& sv) {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n' ||
            sv.front() == '\r' || sv.front() == '\v' || sv.front() == '\f')) {
      sv.remove_prefix(1);
    }
  };
  auto consume_literal = [](std::string_view& sv, std::string_view lit) {
    if (!sv.starts_with(lit)) return false;
    sv.remove_prefix(lit.size());
    return true;
  };
  auto parse_int = [&](std::string_view& sv, int& out) {
    skip_ws(sv);
    int val = 0;
    const char* begin = sv.data();
    const char* end = begin + sv.size();
    const auto [ptr, ec] = std::from_chars(begin, end, val);
    if (ec != std::errc{}) return false;
    sv.remove_prefix(static_cast<size_t>(ptr - begin));
    out = val;
    return true;
  };

  struct MmTile { int tm, tn, nsg, nbuf; };
  auto parse_mm_tile = [&](std::string_view sv, MmTile& out) {
    int tm = 0, tn = 0, nbuf = 0;
    if (!parse_int(sv, tm) || !consume_literal(sv, "x") || !parse_int(sv, tn) ||
        !consume_literal(sv, "_b") || !parse_int(sv, nbuf)) {
      return false;
    }
    int nsg = (tm == 128 && tn == 128) ? 8 : 4;
    if (consume_literal(sv, "_s")) {
      int sg = 0;
      if (!parse_int(sv, sg)) return false;
      nsg = sg;
    }
    skip_ws(sv);
    if (!sv.empty()) return false;
    out = MmTile{tm, tn, nsg, nbuf};
    return true;
  };

  // Valid mm_tile strings (with and without _s suffix, plus optional whitespace).
  {
    MmTile r{32, 64, 4, 2};
    CHECK(parse_mm_tile("64x64_b2", r) && r.tm == 64 && r.tn == 64 && r.nsg == 4 && r.nbuf == 2,
          "mm_tile 64x64_b2");
    CHECK(parse_mm_tile("128x128_b2", r) && r.tm == 128 && r.tn == 128 && r.nsg == 8 && r.nbuf == 2,
          "mm_tile 128x128_b2 default nsg=8");
    CHECK(parse_mm_tile("128x128_b2_s4", r) && r.tm == 128 && r.tn == 128 && r.nsg == 4 && r.nbuf == 2,
          "mm_tile 128x128_b2_s4 explicit nsg");
    CHECK(parse_mm_tile(" 64x 128_b 3_s 8 ", r) && r.tm == 64 && r.tn == 128 && r.nsg == 8 && r.nbuf == 3,
          "mm_tile optional whitespace");
  }

  // Malformed / overflowing mm_tile strings must leave defaults completely intact.
  const char* bad_mm[] = {
      "",
      "abc",
      "64x64",
      "64x64_b",
      "64x64_b2_s",
      "64x64_b2_sabc",
      "64x64_b2_s999999999999",
      "999999999999x64_b2",
      "64x999999999999_b2",
      "64x64_b999999999999",
      "64x64_b2_extra",
  };
  for (const char* s : bad_mm) {
    MmTile r{32, 64, 4, 2};
    CHECK(!parse_mm_tile(s, r) && r.tm == 32 && r.tn == 64 && r.nsg == 4 && r.nbuf == 2,
          "bad mm_tile '%s' must fail without partial overwrite", s);
  }

  struct MoeRKern { int tm, tn, tk, nsg; };
  auto parse_moe_rk = [&](std::string_view sv, MoeRKern& out) {
    int tm = 0, tn = 0, tk = 0, nsg = 0;
    if (!parse_int(sv, tm) || !consume_literal(sv, "x") || !parse_int(sv, tn) ||
        !consume_literal(sv, "k") || !parse_int(sv, tk) ||
        !consume_literal(sv, "s") || !parse_int(sv, nsg)) {
      return false;
    }
    skip_ws(sv);
    if (!sv.empty()) return false;
    out = MoeRKern{tm, tn, tk, nsg};
    return true;
  };

  // Valid moe_rk strings.
  {
    MoeRKern d{64, 16, 64, 4};
    CHECK(parse_moe_rk("32x32k64s8", d) && d.tm == 32 && d.tn == 32 && d.tk == 64 && d.nsg == 8,
          "moe_rk 32x32k64s8");
    CHECK(parse_moe_rk(" 48x 16k 32s 4 ", d) && d.tm == 48 && d.tn == 16 && d.tk == 32 && d.nsg == 4,
          "moe_rk optional whitespace");
  }

  // Malformed / partial / overflowing moe_rk strings must leave defaults intact.
  const char* bad_moe[] = {
      "",
      "garbage",
      "64x16",
      "64x16k32",
      "64x16k32s",
      "64x16k32sabc",
      "999999999999x16k32s4",
      "64x16k999999999999s4",
      "64x16k32s999999999999",
      "64x16k32s4extra",
  };
  for (const char* s : bad_moe) {
    MoeRKern d{64, 16, 64, 4};
    CHECK(!parse_moe_rk(s, d) && d.tm == 64 && d.tn == 16 && d.tk == 64 && d.nsg == 4,
          "bad moe_rk '%s' must fail without partial overwrite", s);
  }
}

int main() {
  test_memory_profiles();
  test_swap_grew_invariants();
  test_live_mem_status();
  test_arena_remainder_partitioning();
  test_parse_meminfo_kb();
  test_tile_override_parsers();
  printf("test_memguard_arena: %s\n", g_fails ? "FAILED" : "all checks OK");
  return g_fails ? 1 : 0;
}
