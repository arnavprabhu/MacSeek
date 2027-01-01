// CPU unit tests for startup optimization helpers:
//   1. Adaptive memory settling target calculation and state transitions (vs legacy 250 ms loop)
//   2. Precompiled metallib path resolution and .metal source fallback
//   3. Bit-exact parallel router BF16 check, F32->BF16 copy, and pred_w Q4_0 / Q8_0 quantization
//   4. Model-aware warmup_verify pipeline selection from ExpertLayout
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "core/startup.hpp"
#include "store/memguard.hpp"

using namespace ms;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::abort();                                                                      \
    }                                                                                    \
  } while (0)

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

// ---- 1. Adaptive memory settling ----

void test_adaptive_settling() {
  SettleConfig cfg;
  CHECK(cfg.adaptive);  // MACSEEK_SETTLE_ADAPTIVE defaults to 1 (adaptive 50 ms loop; 0 = legacy 250 ms rollback)
  cfg.planned = 2 * kGiB;
  cfg.headroom = 3 * kGiB;
  cfg.cap = (uint64_t)(45.5 * (double)kGiB);
  cfg.gpu_budget = 60 * kGiB;
  cfg.adaptive = true;

  // 1a. Target calculation: small self_footprint -> capped by cfg.cap (45.5 + 2 + 3 = 50.5 GiB).
  {
    MemStatus m;
    m.self_footprint = 8 * kGiB;  // gpu_budget - self - planned = 50 GiB > 45.5 GiB
    CHECK(settle_target_bytes(m, cfg) == cfg.cap + cfg.planned + cfg.headroom);
  }

  // 1b. Target calculation: larger self_footprint (15 GiB) reduces effective cap to 43 GiB -> target 48 GiB.
  {
    MemStatus m;
    m.self_footprint = 15 * kGiB;  // gpu_budget - 15 - 2 = 43 GiB < 45.5 GiB
    CHECK(settle_target_bytes(m, cfg) == 43 * kGiB + 2 * kGiB + 3 * kGiB);
  }

  // 1c. Target calculation: underflow guard when self_footprint + planned >= gpu_budget -> effective_cap = 0.
  {
    MemStatus m;
    m.self_footprint = 59 * kGiB;
    CHECK(settle_target_bytes(m, cfg) == cfg.planned + cfg.headroom);
  }

  // 1d. Legacy target ignores self_footprint and gpu_budget.
  {
    SettleConfig lcfg = cfg;
    lcfg.adaptive = false;
    MemStatus m;
    m.self_footprint = 20 * kGiB;
    CHECK(settle_target_bytes(m, lcfg) == lcfg.planned + lcfg.headroom + lcfg.cap);
  }

  // 1e. Immediate exit (0 probes, 0 sleep) when already at or above adaptive target.
  {
    MemStatus m0;
    m0.self_footprint = 15 * kGiB;  // target = 48 GiB
    m0.available = 48 * kGiB;
    int probes = -1;
    int total_sleep = 0;
    MemStatus res = settle_memory(
        m0, cfg,
        []() {
          CHECK(false && "should not probe when already above target");
          return MemStatus{};
        },
        [&](int us) { total_sleep += us; }, &probes);
    CHECK(probes == 0);
    CHECK(total_sleep == 0);
    CHECK(res.available == 48 * kGiB);
  }

  // 1f. Already-stable memory below target exits after 2 consecutive 50 ms probes (100 ms total).
  {
    MemStatus m0;
    m0.self_footprint = 9 * kGiB;
    m0.available = 44 * kGiB;
    std::vector<uint64_t> seq = {
        44 * kGiB + 10 * kMiB,  // delta 10 MiB < 64 MiB -> stable_count = 1
        44 * kGiB + 20 * kMiB,  // delta 10 MiB < 64 MiB -> stable_count = 2 -> exit
        44 * kGiB + 30 * kMiB,  // should not be reached
    };
    size_t idx = 0;
    std::vector<int> sleeps;
    int probes = 0;
    MemStatus res = settle_memory(
        m0, cfg,
        [&]() {
          MemStatus m = m0;
          m.available = seq[idx++];
          return m;
        },
        [&](int us) { sleeps.push_back(us); }, &probes);
    CHECK(probes == 2);
    CHECK(sleeps.size() == 2);
    CHECK(sleeps[0] == 50000 && sleeps[1] == 50000);
    CHECK(res.available == 44 * kGiB + 20 * kMiB);
  }

  // 1g. Rising available memory (exiting process reclamation) resets stability counter and waits until settled.
  {
    MemStatus m0;
    m0.self_footprint = 9 * kGiB;
    m0.available = 30 * kGiB;
    std::vector<uint64_t> seq = {
        32 * kGiB,              // +2 GiB -> stable_count = 0
        32 * kGiB + 10 * kMiB,  // +10 MiB -> stable_count = 1
        35 * kGiB,              // +~3 GiB -> reset stable_count = 0
        35 * kGiB + 32 * kMiB,  // +32 MiB -> stable_count = 1
        35 * kGiB + 32 * kMiB,  // +0 MiB -> stable_count = 2 -> exit
    };
    size_t idx = 0;
    int probes = 0;
    MemStatus res = settle_memory(
        m0, cfg,
        [&]() {
          MemStatus m = m0;
          m.available = seq[idx++];
          return m;
        },
        [](int) {}, &probes);
    CHECK(probes == 5);
    CHECK(res.available == 35 * kGiB + 32 * kMiB);
  }

  // 1h. Rising memory that crosses target exits immediately without waiting for 2 stable probes.
  {
    MemStatus m0;
    m0.self_footprint = 15 * kGiB;  // target = 48 GiB
    m0.available = 40 * kGiB;
    std::vector<uint64_t> seq = {45 * kGiB, 49 * kGiB};
    size_t idx = 0;
    int probes = 0;
    MemStatus res = settle_memory(
        m0, cfg,
        [&]() {
          MemStatus m = m0;
          m.available = seq[idx++];
          return m;
        },
        [](int) {}, &probes);
    CHECK(probes == 2);
    CHECK(res.available == 49 * kGiB);
  }

  // 1i. Adaptive loop respects adaptive_max_probes ceiling when memory keeps rising.
  {
    SettleConfig capped = cfg;
    capped.adaptive_max_probes = 6;
    MemStatus m0;
    m0.self_footprint = 8 * kGiB;
    m0.available = 10 * kGiB;
    int probes = 0;
    uint64_t cur = m0.available;
    MemStatus res = settle_memory(
        m0, capped,
        [&]() {
          cur += 256 * kMiB;
          MemStatus m = m0;
          m.available = cur;
          return m;
        },
        [](int) {}, &probes);
    CHECK(probes == 6);
    CHECK(res.available == 10 * kGiB + 6 * 256 * kMiB);
  }

  // 1j. Legacy mode (MACSEEK_SETTLE_ADAPTIVE=0) forces 4 x 250 ms = 1.0 s minimum probes.
  {
    SettleConfig lcfg = cfg;
    lcfg.adaptive = false;
    MemStatus m0;
    m0.self_footprint = 9 * kGiB;
    m0.available = 48 * kGiB;  // below 50.5 GiB legacy target
    std::vector<int> sleeps;
    int probes = 0;
    MemStatus res = settle_memory(
        m0, lcfg, [&]() { return m0; }, [&](int us) { sleeps.push_back(us); }, &probes);
    CHECK(probes == 4);
    CHECK(sleeps.size() == 4);
    for (int us : sleeps) CHECK(us == 250000);
    CHECK(res.available == 48 * kGiB);
  }
}

// ---- 2. Metallib path resolution and fallback ----

void test_metallib_resolution() {
  const std::string kBin = "/app/build/macseek.metallib";
  const std::string kSrc = "/app/build/macseek.metal";

  auto make_exists = [](std::initializer_list<std::string> files) {
    std::unordered_set<std::string> present(files);
    return [present](const std::string& p) { return present.count(p) > 0; };
  };

  // 2a. Default precompiled=1 with both .metallib and .metal present -> loads binary .metallib with .metal fallback.
  {
    auto r = resolve_metallib_path(nullptr, kBin, kSrc, true, make_exists({kBin, kSrc}));
    CHECK(r.path == kBin);
    CHECK(r.is_binary);
    CHECK(r.fallback_source == kSrc);
  }

  // 2b. Default precompiled=1 when .metallib is missing (offline tools absent) -> falls back to .metal source.
  {
    auto r = resolve_metallib_path(nullptr, kBin, kSrc, true, make_exists({kSrc}));
    CHECK(r.path == kSrc);
    CHECK(!r.is_binary);
  }

  // 2c. MACSEEK_PRECOMPILED_METALLIB=0 forces .metal source even when .metallib exists.
  {
    auto r = resolve_metallib_path(nullptr, kBin, kSrc, false, make_exists({kBin, kSrc}));
    CHECK(r.path == kSrc);
    CHECK(!r.is_binary);
  }

  // 2d. Empty $MACSEEK_METALLIB behaves identically to unset.
  {
    auto r = resolve_metallib_path("", kBin, kSrc, true, make_exists({kBin, kSrc}));
    CHECK(r.path == kBin);
    CHECK(r.is_binary);
  }

  // 2e. Explicit $MACSEEK_METALLIB=.metallib with precompiled=1 uses explicit binary + sibling fallback.
  {
    const std::string custom_bin = "/tmp/custom.metallib";
    const std::string custom_src = "/tmp/custom.metal";
    auto r = resolve_metallib_path(custom_bin.c_str(), kBin, kSrc, true, make_exists({custom_bin, custom_src}));
    CHECK(r.path == custom_bin);
    CHECK(r.is_binary);
    CHECK(r.fallback_source == custom_src);
  }

  // 2f. Explicit $MACSEEK_METALLIB=.metallib with precompiled=0 switches to sibling .metal source if present.
  {
    const std::string custom_bin = "/tmp/custom.metallib";
    const std::string custom_src = "/tmp/custom.metal";
    auto r = resolve_metallib_path(custom_bin.c_str(), kBin, kSrc, false, make_exists({custom_bin, custom_src}));
    CHECK(r.path == custom_src);
    CHECK(!r.is_binary);
  }

  // 2g. Explicit $MACSEEK_METALLIB=.metal always compiles as source.
  {
    const std::string custom_src = "/tmp/override.metal";
    auto r = resolve_metallib_path(custom_src.c_str(), kBin, kSrc, true, make_exists({custom_src, kBin}));
    CHECK(r.path == custom_src);
    CHECK(!r.is_binary);
  }
}

// ---- 3. Bit-exact parallel router BF16 and pred_w Q4_0 / Q8_0 quantization ----

// Exact single-threaded reference matching original ds41.mm loops.
void serial_ref_pred(const float* const* layer_srcs, uint8_t* dst_all, int n_layers, int R, int C, bool pred_q4) {
  const int nb = C / 32;
  const size_t bb = pred_q4 ? 18 : 34;
  const size_t rb = (size_t)nb * bb;
  for (int l = 0; l < n_layers; l++) {
    const float* src = layer_srcs[l];
    uint8_t* dst = dst_all + (size_t)l * rb * (size_t)R;
    for (int r = 0; r < R; r++) {
      for (int b = 0; b < nb; b++) {
        const float* x = src + (size_t)r * C + b * 32;
        float amax = 0.f;
        for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(x[i]));
        uint8_t* blk = dst + (size_t)r * rb + (size_t)b * bb;
        if (pred_q4) {
          float dd = amax / 7.f, id = dd > 0 ? 1.f / dd : 0.f;
          uint16_t h = f32_to_f16_bits(dd);
          std::memcpy(blk, &h, 2);
          for (int i = 0; i < 16; i++) {
            int q0 = std::clamp((int)std::lround(x[i] * id) + 8, 0, 15);
            int q1 = std::clamp((int)std::lround(x[16 + i] * id) + 8, 0, 15);
            blk[2 + i] = (uint8_t)(q0 | (q1 << 4));
          }
        } else {
          float dd = amax / 127.f, id = dd > 0 ? 1.f / dd : 0.f;
          uint16_t h = f32_to_f16_bits(dd);
          std::memcpy(blk, &h, 2);
          for (int i = 0; i < 32; i++) ((int8_t*)blk)[2 + i] = (int8_t)std::lround(x[i] * id);
        }
      }
    }
  }
}

void test_router_transforms() {
  // 3a. Verify f32_to_f16_bits on key IEEE-754 binary16 boundary values.
  CHECK(f32_to_f16_bits(0.0f) == 0x0000u);
  CHECK(f32_to_f16_bits(-0.0f) == 0x8000u);
  CHECK(f32_to_f16_bits(1.0f) == 0x3C00u);
  CHECK(f32_to_f16_bits(-2.0f) == 0xC000u);
  CHECK(f32_to_f16_bits(65504.0f) == 0x7BFFu);
  CHECK(f32_to_f16_bits(65536.0f) == 0x7C00u);  // overflow -> +Inf
  CHECK(f32_to_f16_bits(std::ldexp(1.0f, -24)) == 0x0001u);  // smallest subnormal

  // 3b. Synthesize 40 layers of [16 x 128] router matrices (all exact BF16 values first).
  constexpr int kLayers = 40;
  constexpr int kR = 16;
  constexpr int kC = 128;
  constexpr size_t kEl = (size_t)kR * kC;

  std::vector<std::vector<uint32_t>> raw_u32(kLayers, std::vector<uint32_t>(kEl));
  std::vector<std::vector<float>> raw_f32(kLayers, std::vector<float>(kEl));
  uint64_t rng = 0x9E3779B97F4A7C15ull;
  auto next_u32 = [&]() -> uint32_t {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return (uint32_t)((rng * 2685821657736338717ull) >> 32);
  };

  for (int l = 0; l < kLayers; l++) {
    for (size_t i = 0; i < kEl; i++) {
      // Zero out one whole block per layer to test amax == 0 edge case.
      if (i < 32) {
        raw_f32[l][i] = 0.0f;
        raw_u32[l][i] = 0u;
        continue;
      }
      // Generate exact-BF16 floats in [-3.5, 3.5] (low 16 bits zero).
      float v = ((float)(int32_t)(next_u32() % 2001) - 1000.0f) * 0.0035f;
      uint32_t u = std::bit_cast<uint32_t>(v) & 0xFFFF0000u;
      v = std::bit_cast<float>(u);
      raw_u32[l][i] = u;
      raw_f32[l][i] = v;
    }
  }

  std::vector<const uint32_t*> u32_ptrs(kLayers);
  std::vector<const float*> f32_ptrs(kLayers);
  for (int l = 0; l < kLayers; l++) {
    u32_ptrs[l] = raw_u32[l].data();
    f32_ptrs[l] = raw_f32[l].data();
  }

  // BF16 exact check: all layers pass in both serial and parallel modes.
  CHECK(router_layers_all_bf16_exact(u32_ptrs.data(), kLayers, kEl, false));
  CHECK(router_layers_all_bf16_exact(u32_ptrs.data(), kLayers, kEl, true, 4));

  // BF16 copy: byte-exact between serial and parallel.
  std::vector<uint16_t> bf16_serial(kLayers * kEl, 0xAAAAu);
  std::vector<uint16_t> bf16_par(kLayers * kEl, 0x5555u);
  router_f32_to_bf16(u32_ptrs.data(), bf16_serial.data(), kLayers, kEl, false);
  router_f32_to_bf16(u32_ptrs.data(), bf16_par.data(), kLayers, kEl, true, 4);
  CHECK(bf16_serial == bf16_par);
  for (int l = 0; l < kLayers; l++) {
    for (size_t i = 0; i < kEl; i++) {
      CHECK(bf16_par[(size_t)l * kEl + i] == (uint16_t)(raw_u32[l][i] >> 16));
    }
  }

  // Flip a single low bit in layer 37 -> both serial and parallel detect non-BF16.
  raw_u32[37][kEl - 1] |= 0x0001u;
  CHECK(!router_layers_all_bf16_exact(u32_ptrs.data(), kLayers, kEl, false));
  CHECK(!router_layers_all_bf16_exact(u32_ptrs.data(), kLayers, kEl, true, 4));
  raw_u32[37][kEl - 1] &= 0xFFFF0000u;

  // pred_w Q4_0 and Q8_0: byte-exact between serial reference, serial helper, and parallel helper.
  for (bool pred_q4 : {true, false}) {
    const size_t bb = pred_q4 ? 18 : 34;
    const size_t total_bytes = (size_t)kLayers * (size_t)kR * (size_t)(kC / 32) * bb;
    std::vector<uint8_t> ref(total_bytes, 0xCCu);
    std::vector<uint8_t> ser(total_bytes, 0xAAu);
    std::vector<uint8_t> par(total_bytes, 0x55u);

    serial_ref_pred(f32_ptrs.data(), ref.data(), kLayers, kR, kC, pred_q4);
    router_quantize_pred(f32_ptrs.data(), ser.data(), kLayers, kR, kC, pred_q4, false);
    router_quantize_pred(f32_ptrs.data(), par.data(), kLayers, kR, kC, pred_q4, true, 4);

    CHECK(ser == ref);
    CHECK(par == ref);

    // BF16 -> F32 round-trip and mixed/all-BF16 router pred_w quantization must be byte-exact with F32.
    std::vector<uint32_t> widened(kEl, 0xDEADBEEFu);
    bf16_to_f32_layer(bf16_par.data(), widened.data(), kEl);
    CHECK(widened == raw_u32[0]);

    std::vector<const void*> bf16_ptrs(kLayers);
    std::vector<uint8_t> all_bf16_flags(kLayers, 1);
    std::vector<const void*> mix_ptrs(kLayers);
    std::vector<uint8_t> mix_flags(kLayers, 0);
    for (int l = 0; l < kLayers; l++) {
      bf16_ptrs[l] = bf16_par.data() + (size_t)l * kEl;
      if (l % 2 == 0) {
        mix_ptrs[l] = bf16_ptrs[l];
        mix_flags[l] = 1;
      } else {
        mix_ptrs[l] = raw_f32[l].data();
        mix_flags[l] = 0;
      }
    }
    std::vector<uint8_t> bf16_ser(total_bytes, 0x11u);
    std::vector<uint8_t> bf16_p(total_bytes, 0x22u);
    std::vector<uint8_t> mix_p(total_bytes, 0x33u);
    router_quantize_pred_mixed(bf16_ptrs.data(), all_bf16_flags.data(), bf16_ser.data(), kLayers, kR, kC, pred_q4, false);
    router_quantize_pred_mixed(bf16_ptrs.data(), all_bf16_flags.data(), bf16_p.data(), kLayers, kR, kC, pred_q4, true, 4);
    router_quantize_pred_mixed(mix_ptrs.data(), mix_flags.data(), mix_p.data(), kLayers, kR, kC, pred_q4, true, 4);
    CHECK(bf16_ser == ref);
    CHECK(bf16_p == ref);
    CHECK(mix_p == ref);

    // 3c. Fused single-pass router_prepare_weights: 0-ULP byte-exact with 3-pass sequence (BF16-exact case).
    std::vector<uint16_t> fused_bf16_ser(kLayers * kEl, 0xAAAAu);
    std::vector<uint16_t> fused_bf16_par(kLayers * kEl, 0x5555u);
    std::vector<uint8_t> fused_pred_ser(total_bytes, 0x44u);
    std::vector<uint8_t> fused_pred_par(total_bytes, 0x66u);
    CHECK(router_prepare_weights(f32_ptrs.data(), fused_bf16_ser.data(), fused_pred_ser.data(), kLayers, kR, kC,
                                 pred_q4, false));
    CHECK(router_prepare_weights(f32_ptrs.data(), fused_bf16_par.data(), fused_pred_par.data(), kLayers, kR, kC,
                                 pred_q4, true, 4));
    CHECK(fused_bf16_ser == bf16_serial);
    CHECK(fused_bf16_par == bf16_serial);
    CHECK(fused_pred_ser == ref);
    CHECK(fused_pred_par == ref);

    // Null bf16_dst_all still returns accurate BF16-exactness and byte-exact pred_w.
    std::vector<uint8_t> fused_pred_nobf16(total_bytes, 0x77u);
    CHECK(router_prepare_weights(f32_ptrs.data(), nullptr, fused_pred_nobf16.data(), kLayers, kR, kC, pred_q4, true, 4));
    CHECK(fused_pred_nobf16 == ref);

    // 3d. Non-BF16-exact fallback cases (late layer 37 and early layer 0):
    //     router_prepare_weights must return false AND still produce 0-ULP byte-exact pred_w.
    for (int bad_layer : {37, 0}) {
      const size_t bad_idx = bad_layer == 0 ? 33 : (kEl - 1);
      const uint32_t orig_u = raw_u32[bad_layer][bad_idx];
      const float orig_f = raw_f32[bad_layer][bad_idx];
      uint32_t perturbed_u = orig_u | 0x0001u;
      const float perturbed_f = std::bit_cast<float>(perturbed_u);
      raw_u32[bad_layer][bad_idx] = perturbed_u;
      raw_f32[bad_layer][bad_idx] = perturbed_f;

      std::vector<uint8_t> nonexact_ref(total_bytes, 0xCCu);
      router_quantize_pred(f32_ptrs.data(), nonexact_ref.data(), kLayers, kR, kC, pred_q4, false);

      std::vector<uint16_t> discard_bf16_ser(kLayers * kEl, 0xAAAAu);
      std::vector<uint16_t> discard_bf16_par(kLayers * kEl, 0x5555u);
      std::vector<uint8_t> nonexact_ser(total_bytes, 0x88u);
      std::vector<uint8_t> nonexact_par(total_bytes, 0x99u);
      CHECK(!router_layers_all_bf16_exact(u32_ptrs.data(), kLayers, kEl, false));
      CHECK(!router_prepare_weights(f32_ptrs.data(), discard_bf16_ser.data(), nonexact_ser.data(), kLayers, kR, kC,
                                    pred_q4, false));
      CHECK(!router_prepare_weights(f32_ptrs.data(), discard_bf16_par.data(), nonexact_par.data(), kLayers, kR, kC,
                                    pred_q4, true, 4));
      CHECK(nonexact_ser == nonexact_ref);
      CHECK(nonexact_par == nonexact_ref);

      raw_u32[bad_layer][bad_idx] = orig_u;
      raw_f32[bad_layer][bad_idx] = orig_f;
    }
  }
  CHECK(router_prepare_weights(nullptr, nullptr, nullptr, 0, kR, kC, true, true, 4));
}

// ---- 4. Model-aware warmup_verify pipeline selection ----

ExpertLayout make_layout(const std::vector<std::tuple<GType, GType, GType>>& layer_types) {
  ExpertLayout layout;
  layout.n_layers = (int)layer_types.size();
  layout.n_experts = 384;
  layout.layers.resize(layer_types.size());
  for (size_t i = 0; i < layer_types.size(); i++) {
    layout.layers[i].mat[0].type = std::get<0>(layer_types[i]);
    layout.layers[i].mat[1].type = std::get<1>(layer_types[i]);
    layout.layers[i].mat[2].type = std::get<2>(layer_types[i]);
  }
  return layout;
}

bool has_pipe(const std::vector<std::string>& pipes, const std::string& name) {
  return std::find(pipes.begin(), pipes.end(), name) != pipes.end();
}

void test_warmup_verify_pipelines() {
  // 4a. Pure MXFP4 model -> includes all 5 mxfp4 routed kernels and NO iq1_s / iq2_xxs kernels.
  {
    ExpertLayout layout = make_layout({
        {GType::MXFP4, GType::MXFP4, GType::MXFP4},
        {GType::MXFP4, GType::MXFP4, GType::MXFP4},
    });
    auto pipes = warmup_verify_pipelines(layout, 8);
    CHECK(has_pipe(pipes, "q_moe_gu_t_r_2d_mxfp4_r2"));
    CHECK(has_pipe(pipes, "q_moe_gu_t_r_u1_mxfp4_r2"));
    CHECK(has_pipe(pipes, "q_moe_gu_t_r_u2_mxfp4_r2"));
    CHECK(has_pipe(pipes, "q_moe_gu_t_r_uM_mxfp4_r1"));
    CHECK(has_pipe(pipes, "q_moe_down_t_r_b_mxfp4_r4"));
    CHECK(!has_pipe(pipes, "q_moe_gu_t_r_2d_iq1_s_r2"));
    CHECK(!has_pipe(pipes, "q_moe_down_t_r_b_iq1_s_r4"));
    CHECK(!has_pipe(pipes, "q_moe_gu_t_r_2d_iq2_xxs_r2"));
    CHECK(!has_pipe(pipes, "q_moe_down_t_r_b_iq2_xxs_r4"));
    // No duplicates.
    std::set<std::string> uniq(pipes.begin(), pipes.end());
    CHECK(uniq.size() == pipes.size());
  }

  // 4b. Mixed UD-IQ1_S model (L0: IQ1_S/IQ1_S/IQ1_S, L1: IQ1_S/IQ1_S/IQ2_XXS) ->
  //     gate/up warms only iq1_s; down warms both iq1_s and iq2_xxs.
  {
    ExpertLayout layout = make_layout({
        {GType::IQ1_S, GType::IQ1_S, GType::IQ1_S},
        {GType::IQ1_S, GType::IQ1_S, GType::IQ2_XXS},
    });
    auto pipes = warmup_verify_pipelines(layout, 8);
    CHECK(has_pipe(pipes, "q_moe_gu_t_r_2d_iq1_s_r2"));
    CHECK(has_pipe(pipes, "q_moe_down_t_r_b_iq1_s_r4"));
    CHECK(has_pipe(pipes, "q_moe_down_t_r_b_iq2_xxs_r4"));
    CHECK(!has_pipe(pipes, "q_moe_gu_t_r_2d_iq2_xxs_r2"));
    CHECK(!has_pipe(pipes, "q_moe_gu_t_r_2d_mxfp4_r2"));
  }

  // 4c. Full IQ1_S + IQ2_XXS model (both gate/up and down use both types) -> all 10 routed kernels present.
  {
    ExpertLayout layout = make_layout({
        {GType::IQ1_S, GType::IQ1_S, GType::IQ1_S},
        {GType::IQ2_XXS, GType::IQ2_XXS, GType::IQ2_XXS},
    });
    auto pipes = warmup_verify_pipelines(layout, 8);
    for (const char* rq : {"iq1_s", "iq2_xxs"}) {
      CHECK(has_pipe(pipes, std::string("q_moe_gu_t_r_2d_") + rq + "_r2"));
      CHECK(has_pipe(pipes, std::string("q_moe_gu_t_r_u1_") + rq + "_r2"));
      CHECK(has_pipe(pipes, std::string("q_moe_gu_t_r_u2_") + rq + "_r2"));
      CHECK(has_pipe(pipes, std::string("q_moe_gu_t_r_uM_") + rq + "_r1"));
      CHECK(has_pipe(pipes, std::string("q_moe_down_t_r_b_") + rq + "_r4"));
    }
    CHECK(has_pipe(pipes, "q_mvn_q4_0_r1_n8"));
    CHECK(has_pipe(pipes, "arch_router_fused_bf16_n"));
    CHECK(has_pipe(pipes, "attn_topk_final_u"));
  }

  // 4d. Smaller max_k (e.g. 2) omits n=4/6/8 pipelines and q_mvn_*_n8.
  {
    ExpertLayout layout = make_layout({{GType::Q1_0, GType::Q1_0, GType::Q1_0}});
    auto pipes = warmup_verify_pipelines(layout, 2);
    CHECK(has_pipe(pipes, "q_mv_b_q6_k_r1_n2"));
    CHECK(!has_pipe(pipes, "q_mv_b_q6_k_r1_n4"));
    CHECK(!has_pipe(pipes, "q_mvn_q4_0_r1_n8"));
    CHECK(has_pipe(pipes, "q_moe_gu_t_r_2d_q1_0_r2"));
    CHECK(has_pipe(pipes, "q_moe_down_t_r_b_q1_0_r4"));
  }

  // 4e. MACSEEK_MOE_GU_UM8 is opt-in: unset omits uM8 pipelines, =1 warms them.
  {
    const char* prev = std::getenv("MACSEEK_MOE_GU_UM8");
    const bool had_prev = prev != nullptr;
    const std::string saved = had_prev ? prev : "";
    ExpertLayout layout = make_layout({{GType::IQ1_S, GType::IQ1_S, GType::IQ1_S}});
    unsetenv("MACSEEK_MOE_GU_UM8");
    auto off = warmup_verify_pipelines(layout, 8);
    CHECK(!has_pipe(off, "q_moe_gu_t_r_uM8_iq1_s_r1"));
    setenv("MACSEEK_MOE_GU_UM8", "1", 1);
    auto on = warmup_verify_pipelines(layout, 8);
    CHECK(has_pipe(on, "q_moe_gu_t_r_uM8_iq1_s_r1"));
    if (had_prev) setenv("MACSEEK_MOE_GU_UM8", saved.c_str(), 1);
    else unsetenv("MACSEEK_MOE_GU_UM8");
  }
}

// ---- 5. Async slot-guarded arena prefault with sync prefix ----

std::vector<ExpertClassInfo> make_prefault_classes() {
  // Mirrors UD-IQ1_S 3-class layout (~7 MiB, ~8 MiB, ~9 MiB slots) scaled to realistic counts.
  std::vector<ExpertClassInfo> classes(3);
  classes[0].slot_bytes = 7 * kMiB;
  classes[0].n_slots = 1000;
  classes[0].layers = {0, 1, 2, 3};
  classes[1].slot_bytes = 8 * kMiB;
  classes[1].n_slots = 500;
  classes[1].layers = {4, 5};
  classes[2].slot_bytes = 9 * kMiB;
  classes[2].n_slots = 250;
  classes[2].layers = {6};
  return classes;
}

std::vector<std::vector<int>> make_free_lists(const std::vector<ExpertClassInfo>& classes) {
  int total = 0;
  std::vector<int> slot_cls;
  for (size_t c = 0; c < classes.size(); c++) {
    for (int i = 0; i < classes[c].n_slots; i++) {
      slot_cls.push_back((int)c);
      total++;
    }
  }
  std::vector<std::vector<int>> free_lists(classes.size());
  // Match ExpertCache::ExpertCache: push high-to-low so back() is lowest index, front() is highest index.
  for (int s = total - 1; s >= 0; s--) {
    free_lists[(size_t)slot_cls[(size_t)s]].push_back(s);
  }
  return free_lists;
}

void test_arena_prefault_planning() {
  const auto classes = make_prefault_classes();

  // 5a. Disabled modes: prefault=0, dry_io=1, wired=1 (mlock).
  {
    ArenaPrefaultConfig cfg;
    cfg.prefault = false;
    auto p = plan_arena_prefault(classes, cfg);
    CHECK(p.mode == ArenaPrefaultMode::Disabled);
    CHECK(p.total_sync_slots == 0 && p.total_async_slots == 0 && p.bg_threads == 0);

    cfg = ArenaPrefaultConfig{};
    cfg.dry_io = true;
    p = plan_arena_prefault(classes, cfg);
    CHECK(p.mode == ArenaPrefaultMode::Disabled);

    cfg = ArenaPrefaultConfig{};
    cfg.wired = true;
    p = plan_arena_prefault(classes, cfg);
    CHECK(p.mode == ArenaPrefaultMode::Disabled);
  }

  // 5b. Default (opt-in async disabled) and MACSEEK_ARENA_PREFAULT_ASYNC=0 -> exact legacy SyncFull mode.
  {
    ArenaPrefaultConfig cfg;
    CHECK(!cfg.async);
    CHECK(!ExpertCacheOptions{}.prefault_async);
    auto p = plan_arena_prefault(classes, cfg);
    CHECK(p.mode == ArenaPrefaultMode::SyncFull);
    CHECK(p.sync_slots_per_class[0] == 1000);
    CHECK(p.sync_slots_per_class[1] == 500);
    CHECK(p.sync_slots_per_class[2] == 250);
    CHECK(p.total_sync_slots == 1750);
    CHECK(p.total_async_slots == 0);
    CHECK(p.bg_threads == 0);
  }

  // 5c. Opt-in SyncPrefixAsyncTail with 512 MiB budget and floor 12 slots/class.
  {
    ArenaPrefaultConfig cfg;
    cfg.async = true;
    cfg.sync_budget_bytes = 512 * kMiB;
    cfg.min_slots_per_class = 12;
    cfg.bg_threads = 2;
    auto p = plan_arena_prefault(classes, cfg);
    CHECK(p.mode == ArenaPrefaultMode::SyncPrefixAsyncTail);
    for (size_t c = 0; c < classes.size(); c++) {
      CHECK(p.sync_slots_per_class[c] >= 12);
      CHECK(p.sync_slots_per_class[c] + p.async_slots_per_class[c] == classes[c].n_slots);
    }
    CHECK(p.sync_bytes <= cfg.sync_budget_bytes);
    CHECK(p.sync_bytes + 9 * kMiB > cfg.sync_budget_bytes);  // budget tightly utilized
    CHECK(p.total_sync_slots + p.total_async_slots == 1750);
    CHECK(p.total_async_slots > 1600);
    CHECK(p.bg_threads == 2);
  }

  // 5d. Tiny sync budget (0 MiB) still enforces safe per-class slot floor.
  {
    ArenaPrefaultConfig cfg;
    cfg.async = true;
    cfg.sync_budget_bytes = 0;
    cfg.min_slots_per_class = 12;
    cfg.bg_threads = 99;  // clamped to 8
    auto p = plan_arena_prefault(classes, cfg);
    CHECK(p.mode == ArenaPrefaultMode::SyncPrefixAsyncTail);
    CHECK(p.sync_slots_per_class[0] == 12);
    CHECK(p.sync_slots_per_class[1] == 12);
    CHECK(p.sync_slots_per_class[2] == 12);
    CHECK(p.total_sync_slots == 36);
    CHECK(p.total_async_slots == 1714);
    CHECK(p.bg_threads == 8);
  }

  // 5e. Sync budget >= total arena -> all slots prefaulted synchronously, 0 bg threads spawned.
  {
    ArenaPrefaultConfig cfg;
    cfg.async = true;
    cfg.sync_budget_bytes = 64 * kGiB;
    auto p = plan_arena_prefault(classes, cfg);
    CHECK(p.mode == ArenaPrefaultMode::SyncPrefixAsyncTail);
    CHECK(p.total_sync_slots == 1750);
    CHECK(p.total_async_slots == 0);
    CHECK(p.bg_threads == 0);
  }
}

void test_arena_prefault_pressure_checks() {
  MemStatus base;
  base.total = 64 * kGiB;
  base.available = 20 * kGiB;
  base.swap_used = 100 * kMiB;

  // Healthy: no swap growth, plenty of headroom.
  MemStatus ok = base;
  ok.available = 10 * kGiB;
  CHECK(check_prefault_memory_pressure(base, ok, 3 * kGiB, 0) == PrefaultStopReason::None);

  // Any swap growth with slack=0 -> SwapGrew.
  MemStatus swapped = ok;
  swapped.swap_used = base.swap_used + 16384;
  CHECK(check_prefault_memory_pressure(base, swapped, 3 * kGiB, 0) == PrefaultStopReason::SwapGrew);

  // Within explicit swap slack -> None; beyond -> SwapGrew.
  CHECK(check_prefault_memory_pressure(base, swapped, 3 * kGiB, 64 * 1024) == PrefaultStopReason::None);
  swapped.swap_used = base.swap_used + 128 * kMiB;
  CHECK(check_prefault_memory_pressure(base, swapped, 3 * kGiB, 64 * kMiB) == PrefaultStopReason::SwapGrew);

  // Available below headroom -> LowAvailableMemory; exact equality -> None.
  MemStatus low = base;
  low.available = 3 * kGiB - 1;
  CHECK(check_prefault_memory_pressure(base, low, 3 * kGiB, 0) == PrefaultStopReason::LowAvailableMemory);
  low.available = 3 * kGiB;
  CHECK(check_prefault_memory_pressure(base, low, 3 * kGiB, 0) == PrefaultStopReason::None);
}

void test_arena_prefault_claim_order_and_exclusivity() {
  // 2 classes: class 0 has 6 slots [0..5], class 1 has 6 slots [6..11].
  // Sync prefix = 2 per class: [0, 1] and [6, 7] are Touched; [2..5] and [8..11] are Untouched.
  std::vector<ExpertClassInfo> classes(2);
  classes[0].slot_bytes = 64 * 1024;
  classes[0].n_slots = 6;
  classes[1].slot_bytes = 64 * 1024;
  classes[1].n_slots = 6;

  ArenaPrefaultConfig cfg;
  cfg.async = true;
  cfg.min_slots_per_class = 2;
  cfg.sync_budget_bytes = 0;
  cfg.bg_threads = 2;
  const ArenaPrefaultPlan plan = plan_arena_prefault(classes, cfg);
  CHECK(plan.sync_slots_per_class[0] == 2 && plan.sync_slots_per_class[1] == 2);

  auto free_lists = make_free_lists(classes);
  // Verify initial free_lists ordering: back() is low index (0 and 6), front() is high index (5 and 11).
  CHECK(free_lists[0].back() == 0 && free_lists[0].front() == 5);
  CHECK(free_lists[1].back() == 6 && free_lists[1].front() == 11);

  ArenaPrefaultScheduler sched;
  sched.init(classes, plan);
  CHECK(sched.slot_state_locked(0) == SlotPrefaultState::Touched);
  CHECK(sched.slot_state_locked(1) == SlotPrefaultState::Touched);
  CHECK(sched.slot_state_locked(2) == SlotPrefaultState::Untouched);
  CHECK(sched.slot_state_locked(6) == SlotPrefaultState::Touched);
  CHECK(sched.slot_state_locked(8) == SlotPrefaultState::Untouched);

  // Claim 1: class 0, highest untouched index = 5.
  int cls = -1, slot = -1;
  CHECK(sched.claim_next_locked(free_lists, cls, slot));
  CHECK(cls == 0 && slot == 5);
  CHECK(sched.slot_state_locked(5) == SlotPrefaultState::Claimed);
  CHECK(sched.in_progress_locked() == 1);
  // Slot 5 must NOT be in free_lists[0] while claimed (exclusive ownership).
  CHECK(std::find(free_lists[0].begin(), free_lists[0].end(), 5) == free_lists[0].end());

  // Claim 2: round-robins to class 1, highest untouched index = 11.
  CHECK(sched.claim_next_locked(free_lists, cls, slot));
  CHECK(cls == 1 && slot == 11);
  CHECK(sched.slot_state_locked(11) == SlotPrefaultState::Claimed);
  CHECK(sched.in_progress_locked() == 2);
  CHECK(std::find(free_lists[1].begin(), free_lists[1].end(), 11) == free_lists[1].end());

  // Release slot 5 completed -> transitions to Touched and lands at free_lists[0].back() for demand reuse.
  sched.release_slot_locked(free_lists, 0, 5, true);
  CHECK(sched.slot_state_locked(5) == SlotPrefaultState::Touched);
  CHECK(sched.in_progress_locked() == 1);
  CHECK(free_lists[0].back() == 5);

  // Release slot 11 incomplete (cancelled) -> returns to Untouched and back into free_lists[1].
  sched.release_slot_locked(free_lists, 1, 11, false);
  CHECK(sched.slot_state_locked(11) == SlotPrefaultState::Untouched);
  CHECK(sched.in_progress_locked() == 0);
  CHECK(std::find(free_lists[1].begin(), free_lists[1].end(), 11) != free_lists[1].end());
}

void test_arena_prefault_preloaded_slots() {
  // Static-policy preload consumes low-index free slots (including async tail slots) before background prefault
  // workers spawn. The scheduler must skip those absent slots cleanly and finalize Completed with no hangs or leaks.
  std::vector<ExpertClassInfo> classes(2);
  classes[0].slot_bytes = 64 * 1024;
  classes[0].n_slots = 6;
  classes[1].slot_bytes = 64 * 1024;
  classes[1].n_slots = 6;

  ArenaPrefaultConfig cfg;
  cfg.async = true;
  cfg.min_slots_per_class = 2;
  cfg.sync_budget_bytes = 0;
  cfg.bg_threads = 2;
  const ArenaPrefaultPlan plan = plan_arena_prefault(classes, cfg);
  CHECK(plan.total_sync_slots == 4 && plan.total_async_slots == 8);

  const std::atomic<bool> never_cancel{false};
  MemStatus base;
  base.total = 64 * kGiB;
  base.available = 20 * kGiB;

  // 5j. Partial preload: class 0 preloads 0,1 (sync) + 2,3 (async tail); class 1 preloads 6,7 (sync) + 8,9 (tail).
  {
    std::vector<std::vector<char>> bufs(12, std::vector<char>(64 * 1024, 0));
    auto free_lists = make_free_lists(classes);
    for (int s : {0, 1, 2, 3}) {
      CHECK(free_lists[0].back() == s);
      free_lists[0].pop_back();
    }
    for (int s : {6, 7, 8, 9}) {
      CHECK(free_lists[1].back() == s);
      free_lists[1].pop_back();
    }
    CHECK(free_lists[0].size() == 2 && free_lists[1].size() == 2);

    std::mutex mu;
    std::condition_variable cv;
    ArenaPrefaultScheduler sched;
    sched.init(classes, plan);
    run_arena_prefault_worker(
        sched, mu, cv, free_lists,
        [&](int, int slot, const std::atomic<bool>& cancel_flag) {
          return prefault_touch_pages(bufs[(size_t)slot].data(), bufs[(size_t)slot].size(), 16384, cancel_flag, 1);
        },
        base, [&] { return base; }, 0, 0, 4);

    CHECK(sched.in_progress_locked() == 0);
    const auto st = sched.stats_locked();
    CHECK(st.stop_reason == PrefaultStopReason::Completed);
    CHECK(st.sync_slots_touched == 4);
    CHECK(st.async_slots_claimed == 4);
    CHECK(st.async_slots_completed == 4);
    CHECK(sched.slot_state_locked(2) == SlotPrefaultState::Untouched);
    CHECK(sched.slot_state_locked(3) == SlotPrefaultState::Untouched);
    CHECK(sched.slot_state_locked(8) == SlotPrefaultState::Untouched);
    CHECK(sched.slot_state_locked(9) == SlotPrefaultState::Untouched);
    CHECK(sched.slot_state_locked(4) == SlotPrefaultState::Touched);
    CHECK(sched.slot_state_locked(5) == SlotPrefaultState::Touched);
    CHECK(sched.slot_state_locked(10) == SlotPrefaultState::Touched);
    CHECK(sched.slot_state_locked(11) == SlotPrefaultState::Touched);
    CHECK(free_lists[0].size() == 2 && free_lists[1].size() == 2);
  }

  // 5k. All async tail slots preloaded/absent from free lists -> workers exit immediately with terminal Completed.
  {
    std::vector<std::vector<char>> bufs(12, std::vector<char>(64 * 1024, 0));
    auto free_lists = make_free_lists(classes);
    for (int i = 0; i < 6; i++) free_lists[0].pop_back();
    for (int i = 0; i < 6; i++) free_lists[1].pop_back();
    CHECK(free_lists[0].empty() && free_lists[1].empty());

    std::mutex mu;
    std::condition_variable cv;
    ArenaPrefaultScheduler sched;
    sched.init(classes, plan);
    run_arena_prefault_worker(
        sched, mu, cv, free_lists,
        [&](int, int slot, const std::atomic<bool>& cancel_flag) {
          return prefault_touch_pages(bufs[(size_t)slot].data(), bufs[(size_t)slot].size(), 16384, cancel_flag, 1);
        },
        base, [&] { return base; }, 0, 0, 4);

    CHECK(sched.in_progress_locked() == 0);
    const auto st = sched.stats_locked();
    CHECK(st.stop_reason == PrefaultStopReason::Completed);
    CHECK(st.async_slots_claimed == 0 && st.async_slots_completed == 0);
    CHECK(free_lists[0].empty() && free_lists[1].empty());
  }

  // finalize_locked must not mark Completed while another worker still has an in-progress claimed slot, and must
  // preserve an earlier pressure stop reason.
  {
    auto free_lists = make_free_lists(classes);
    ArenaPrefaultScheduler sched;
    sched.init(classes, plan);
    int cls = -1, slot = -1;
    CHECK(sched.claim_next_locked(free_lists, cls, slot));
    sched.finalize_locked();
    CHECK(sched.stats_locked().stop_reason == PrefaultStopReason::None);
    MemStatus low = base;
    low.available = 1;
    CHECK(!sched.check_and_record_pressure_locked(base, low, 3 * kGiB, 0));
    sched.finalize_locked();
    CHECK(sched.stats_locked().stop_reason == PrefaultStopReason::LowAvailableMemory);
    sched.release_slot_locked(free_lists, cls, slot, false);
  }
}

void test_arena_prefault_concurrent_demand_and_teardown() {
  constexpr size_t kPage = 16384;
  constexpr size_t kPagesPerSlot = 8;  // 128 KiB per slot
  constexpr size_t kSlotBytes = kPage * kPagesPerSlot;

  std::vector<ExpertClassInfo> classes(2);
  classes[0].slot_bytes = kSlotBytes;
  classes[0].n_slots = 40;
  classes[1].slot_bytes = kSlotBytes;
  classes[1].n_slots = 40;

  ArenaPrefaultConfig cfg;
  cfg.async = true;
  cfg.min_slots_per_class = 4;
  cfg.sync_budget_bytes = 0;
  cfg.bg_threads = 2;
  const ArenaPrefaultPlan plan = plan_arena_prefault(classes, cfg);

  // 5f. Concurrent background prefault + simulated demand take_slot_locked / IoPool writes.
  {
    const size_t total_slots = 80;
    std::vector<std::vector<char>> bufs(total_slots, std::vector<char>(kSlotBytes, (char)0x5A));
    auto free_lists = make_free_lists(classes);

    // Sync-touch prefix slots [0..3] and [40..43].
    const std::atomic<bool> never_cancel{false};
    for (int s : {0, 1, 2, 3, 40, 41, 42, 43}) {
      CHECK(prefault_touch_pages(bufs[(size_t)s].data(), kSlotBytes, kPage, never_cancel));
    }

    std::mutex mu;
    std::condition_variable cv;
    ArenaPrefaultScheduler sched;
    sched.init(classes, plan);

    // Track active demand slots to assert zero overlap with background prefaulting.
    std::vector<uint8_t> active_demand(total_slots, 0);
    std::atomic<bool> overlap_detected{false};
    std::atomic<bool> demand_done{false};

    MemStatus base;
    base.total = 64 * kGiB;
    base.available = 20 * kGiB;
    base.swap_used = 0;

    std::vector<std::thread> bg;
    for (int t = 0; t < 2; t++) {
      bg.emplace_back([&] {
        run_arena_prefault_worker(
            sched, mu, cv, free_lists,
            [&](int /*cls*/, int slot, const std::atomic<bool>& cancel_flag) {
              {
                std::lock_guard<std::mutex> g(mu);
                if (active_demand[(size_t)slot]) overlap_detected.store(true);
              }
              return prefault_touch_pages(bufs[(size_t)slot].data(), kSlotBytes, kPage, cancel_flag, 2);
            },
            base, [&] { return base; }, 3 * kGiB, 0, 4);
      });
    }

    // Demand thread repeatedly pops from free_lists[c].back(), writes a non-zero pattern, verifies it stays intact.
    std::thread demand([&] {
      for (int iter = 0; iter < 60; iter++) {
        const int c = iter & 1;
        int s = -1;
        {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&] { return !free_lists[(size_t)c].empty(); });
          s = free_lists[(size_t)c].back();
          free_lists[(size_t)c].pop_back();
          active_demand[(size_t)s] = 1;
        }
        // Simulate IoPool writing payload bytes to every page of the active slot.
        const char marker = (char)(0x11 + (iter % 100));
        for (size_t off = 0; off < kSlotBytes; off += kPage) bufs[(size_t)s][off] = marker;
        std::this_thread::yield();
        for (size_t off = 0; off < kSlotBytes; off += kPage) {
          if (bufs[(size_t)s][off] != marker) overlap_detected.store(true);
        }
        {
          std::lock_guard<std::mutex> g(mu);
          active_demand[(size_t)s] = 0;
          free_lists[(size_t)c].push_back(s);
          cv.notify_all();
        }
      }
      demand_done.store(true);
    });

    demand.join();
    for (auto& t : bg) t.join();

    CHECK(!overlap_detected.load());
    std::lock_guard<std::mutex> g(mu);
    CHECK(sched.in_progress_locked() == 0);
    CHECK(free_lists[0].size() == 40 && free_lists[1].size() == 40);
    const auto st = sched.stats_locked();
    CHECK(st.stop_reason == PrefaultStopReason::Completed);
    CHECK(st.async_slots_claimed == st.async_slots_completed);
    CHECK(st.async_slots_completed > 0);
  }

  // 5g. Memory-pressure early stop: SwapGrew halts background workers before touching all tail slots.
  {
    auto free_lists = make_free_lists(classes);
    std::mutex mu;
    std::condition_variable cv;
    ArenaPrefaultScheduler sched;
    sched.init(classes, plan);

    MemStatus base;
    base.total = 64 * kGiB;
    base.available = 20 * kGiB;
    base.swap_used = 0;

    std::atomic<int> probes{0};
    std::vector<std::thread> bg;
    for (int t = 0; t < 2; t++) {
      bg.emplace_back([&] {
        run_arena_prefault_worker(
            sched, mu, cv, free_lists,
            [](int, int, const std::atomic<bool>&) { return true; },
            base,
            [&] {
              MemStatus cur = base;
              if (probes.fetch_add(1) >= 1) cur.swap_used = 16384;  // trigger SwapGrew
              return cur;
            },
            3 * kGiB, 0, 2);
      });
    }
    for (auto& t : bg) t.join();
    std::lock_guard<std::mutex> g(mu);
    const auto st = sched.stats_locked();
    CHECK(st.stop_reason == PrefaultStopReason::SwapGrew);
    CHECK(st.async_slots_completed < plan.total_async_slots);
    CHECK(sched.in_progress_locked() == 0);
    CHECK(free_lists[0].size() == 40 && free_lists[1].size() == 40);
  }

  // 5h. Memory-pressure early stop: LowAvailableMemory halts background workers early.
  {
    auto free_lists = make_free_lists(classes);
    std::mutex mu;
    std::condition_variable cv;
    ArenaPrefaultScheduler sched;
    sched.init(classes, plan);

    MemStatus base;
    base.total = 64 * kGiB;
    base.available = 10 * kGiB;
    base.swap_used = 0;

    std::vector<std::thread> bg;
    for (int t = 0; t < 2; t++) {
      bg.emplace_back([&] {
        run_arena_prefault_worker(
            sched, mu, cv, free_lists,
            [](int, int, const std::atomic<bool>&) { return true; },
            base,
            [&] {
              MemStatus cur = base;
              cur.available = 2 * kGiB;  // below 3 GiB headroom
              return cur;
            },
            3 * kGiB, 0, 2);
      });
    }
    for (auto& t : bg) t.join();
    std::lock_guard<std::mutex> g(mu);
    const auto st = sched.stats_locked();
    CHECK(st.stop_reason == PrefaultStopReason::LowAvailableMemory);
    CHECK(st.async_slots_completed < plan.total_async_slots);
    CHECK(sched.in_progress_locked() == 0);
    CHECK(free_lists[0].size() == 40 && free_lists[1].size() == 40);
  }

  // 5i. Rapid construct-and-destroy cancellation stress test (32 iterations).
  for (int iter = 0; iter < 32; iter++) {
    std::vector<std::vector<char>> bufs(80, std::vector<char>(kSlotBytes, (char)0x33));
    auto free_lists = make_free_lists(classes);
    std::mutex mu;
    std::condition_variable cv;
    ArenaPrefaultScheduler sched;
    sched.init(classes, plan);

    MemStatus base;
    base.total = 64 * kGiB;
    base.available = 20 * kGiB;
    std::vector<std::thread> bg;
    for (int t = 0; t < 2; t++) {
      bg.emplace_back([&] {
        run_arena_prefault_worker(
            sched, mu, cv, free_lists,
            [&](int /*cls*/, int slot, const std::atomic<bool>& cancel_flag) {
              return prefault_touch_pages(bufs[(size_t)slot].data(), kSlotBytes, kPage, cancel_flag, 1);
            },
            base, [&] { return base; }, 3 * kGiB, 0, 4);
      });
    }
    if (iter % 2 == 0) std::this_thread::yield();
    sched.cancel();
    for (auto& t : bg) t.join();
    std::lock_guard<std::mutex> g(mu);
    CHECK(sched.in_progress_locked() == 0);
    CHECK(free_lists[0].size() == 40 && free_lists[1].size() == 40);
    const auto st = sched.stats_locked();
    CHECK(st.stop_reason == PrefaultStopReason::Cancelled || st.stop_reason == PrefaultStopReason::Completed);
  }
}

}  // namespace

int main() {
  test_adaptive_settling();
  test_metallib_resolution();
  test_router_transforms();
  test_warmup_verify_pipelines();
  test_arena_prefault_planning();
  test_arena_prefault_pressure_checks();
  test_arena_prefault_claim_order_and_exclusivity();
  test_arena_prefault_preloaded_slots();
  test_arena_prefault_concurrent_demand_and_teardown();
  printf("test_startup_helpers: all checks OK\n");
  return 0;
}
