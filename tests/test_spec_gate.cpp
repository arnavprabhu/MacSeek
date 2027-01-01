// Portable CPU unit tests for ms::ds41::SpecGate (per-request adaptive speculative gating helper).
// Covers: opt-in default / warm=0 disables gating, cold-step skip and post-warm k<=1 fallback exclusion from the
// baseline, warm -> window -> disable on slow speculation, keep-enabled on winning speculation, and clean reset.
#include "model/spec_gate.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace ms::ds41;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                              \
    }                                                                            \
  } while (0)

#define CHECK_NEAR(a, b, eps)                                                                      \
  do {                                                                                             \
    const double _a = (a);                                                                         \
    const double _b = (b);                                                                         \
    if (!(std::fabs(_a - _b) <= (eps))) {                                                          \
      fprintf(stderr, "CHECK_NEAR failed at %s:%d: %s (%.6f) vs %s (%.6f)\n", __FILE__, __LINE__, \
              #a, _a, #b, _b);                                                                     \
      std::abort();                                                                                \
    }                                                                                              \
  } while (0)

namespace {

struct ScopedEnv {
  const char* name;
  bool had = false;
  std::string old;
  explicit ScopedEnv(const char* n) : name(n) {
    if (const char* v = getenv(n)) {
      had = true;
      old = v;
    }
    unsetenv(n);
  }
  ~ScopedEnv() {
    if (had) setenv(name, old.c_str(), 1);
    else unsetenv(name);
  }
};

void seed_baseline(SpecGate& g, double ms_each, int n, double cold_ms = 9999.0) {
  g.record_k1_step(cold_ms, true);  // skipped cold first decode step
  for (int i = 0; i < n; i++) g.record_k1_step(ms_each, false);
}

void test_env_defaults_and_warm_zero_disables_gating() {
  ScopedEnv a("MACSEEK_SPEC_ADAPT");
  ScopedEnv w("MACSEEK_SPEC_ADAPT_WARM");

  // Unset -> opt-in default off, warm default 2.
  SpecGateConfig cfg = SpecGate::config_from_env();
  CHECK(cfg.enabled == false);
  CHECK(cfg.warm_samples == 2);
  {
    SpecGate g(cfg);
    CHECK(!g.gating_active());
    CHECK(!g.warming());
    g.record_k1_step(100.0, true);
    g.record_k1_step(100.0, false);
    CHECK(g.baseline_samples() == 0);
    for (int i = 0; i < 12; i++) {
      const auto d = g.record_spec_step(5000.0, 1);
      CHECK(!d.disable);
    }
    CHECK(!g.disabled());
    CHECK(g.window_samples() == 0);
  }

  // Enabled via env but warm=0 -> gating strictly disabled (no warm-up, baseline, window, or disable).
  setenv("MACSEEK_SPEC_ADAPT", "1", 1);
  setenv("MACSEEK_SPEC_ADAPT_WARM", "0", 1);
  cfg = SpecGate::config_from_env();
  CHECK(cfg.enabled == true);
  CHECK(cfg.warm_samples == 0);
  {
    SpecGate g(cfg);
    CHECK(!g.gating_active());
    CHECK(!g.warming());
    g.record_k1_step(9999.0, true);
    g.record_k1_step(100.0, false);
    g.record_k1_step(100.0, false);
    CHECK(g.baseline_samples() == 0);
    for (int i = 0; i < 12; i++) {
      const auto d = g.record_spec_step(5000.0, 1);
      CHECK(!d.disable);
      CHECK(g.window_samples() == 0);
    }
    CHECK(!g.disabled());
  }

  // Disabled config with positive warm also stays inert.
  {
    SpecGateConfig c;
    c.enabled = false;
    c.warm_samples = 4;
    SpecGate g(c);
    CHECK(!g.gating_active());
    CHECK(!g.warming());
    g.record_k1_step(100.0, true);
    g.record_k1_step(100.0, false);
    CHECK(g.baseline_samples() == 0);
    const auto d = g.record_spec_step(5000.0, 1);
    CHECK(!d.disable);
    CHECK(g.window_samples() == 0);
  }

  // Warm env clamping.
  setenv("MACSEEK_SPEC_ADAPT_WARM", "99", 1);
  CHECK(SpecGate::config_from_env().warm_samples == SpecGate::kMaxWarmSamples);
  setenv("MACSEEK_SPEC_ADAPT_WARM", "-3", 1);
  CHECK(SpecGate::config_from_env().warm_samples == 0);
}

void test_baseline_excludes_cold_and_post_warm_fallbacks() {
  SpecGateConfig cfg;
  cfg.enabled = true;
  cfg.warm_samples = 2;
  cfg.window = 4;
  cfg.min_samples = 3;
  cfg.slow_ratio = 1.20;
  SpecGate g(cfg);
  CHECK(g.gating_active());
  CHECK(g.warming());

  // Cold first decode step is skipped and does not complete warm-up.
  g.record_k1_step(9000.0, true);
  CHECK(g.baseline_samples() == 0);
  CHECK(g.warming());
  CHECK_NEAR(g.baseline_ms_per_tok(), 0.0, 1e-12);

  // Speculative steps before baseline is ready are ignored.
  CHECK(!g.record_spec_step(1000.0, 1).disable);
  CHECK(g.window_samples() == 0);

  g.record_k1_step(100.0, false);
  CHECK(g.baseline_samples() == 1);
  CHECK(g.warming());
  g.record_k1_step(140.0, false);
  CHECK(g.baseline_samples() == 2);
  CHECK(!g.warming());
  CHECK(g.baseline_ready());
  CHECK_NEAR(g.baseline_ms_per_tok(), 120.0, 1e-12);

  // Post-warm k<=1 propose() fallbacks must not contaminate the baseline.
  for (int i = 0; i < 5; i++) g.record_k1_step(5000.0, false);
  CHECK(g.baseline_samples() == 2);
  CHECK_NEAR(g.baseline_ms_per_tok(), 120.0, 1e-12);
}

void test_slow_speculation_disables_after_min_samples() {
  SpecGateConfig cfg;
  cfg.enabled = true;
  cfg.warm_samples = 2;
  cfg.window = 4;
  cfg.min_samples = 4;
  cfg.slow_ratio = 1.20;
  SpecGate g(cfg);
  seed_baseline(g, 100.0, 2);
  CHECK_NEAR(g.baseline_ms_per_tok(), 100.0, 1e-12);

  // 350 ms / 2 tokens = 175 ms/tok > 100 * 1.20.
  for (int i = 0; i < 3; i++) {
    const auto d = g.record_spec_step(350.0, 2);
    CHECK(!d.disable);
    CHECK(!g.disabled());
    CHECK(g.window_samples() == i + 1);
  }
  const auto d = g.record_spec_step(350.0, 2);
  CHECK(d.disable);
  CHECK(g.disabled());
  CHECK_NEAR(d.window_ms_per_tok, 175.0, 1e-12);
  CHECK_NEAR(d.baseline_ms_per_tok, 100.0, 1e-12);

  // Latched until reset.
  const auto again = g.record_spec_step(10.0, 10);
  CHECK(again.disable);
  CHECK(g.disabled());
  CHECK_NEAR(g.baseline_ms_per_tok(), 100.0, 1e-12);
}

void test_winning_speculation_stays_enabled() {
  SpecGateConfig cfg;
  cfg.enabled = true;
  cfg.warm_samples = 1;
  cfg.window = 4;
  cfg.min_samples = 3;
  cfg.slow_ratio = 1.20;
  SpecGate g(cfg);
  seed_baseline(g, 100.0, 1);
  CHECK_NEAR(g.baseline_ms_per_tok(), 100.0, 1e-12);

  // 250 ms / 4 tokens = 62.5 ms/tok; run past the window size to exercise ring wrap-around.
  for (int i = 0; i < 12; i++) {
    const auto d = g.record_spec_step(250.0, 4);
    CHECK(!d.disable);
    CHECK(!g.disabled());
    CHECK_NEAR(d.window_ms_per_tok, 62.5, 1e-12);
    CHECK_NEAR(d.baseline_ms_per_tok, 100.0, 1e-12);
  }
  CHECK(g.window_samples() == cfg.window);

  // Exactly at the threshold (120 ms/tok) is kept; only strictly slower disables.
  SpecGate at(cfg);
  seed_baseline(at, 100.0, 1);
  for (int i = 0; i < 3; i++) {
    const auto d = at.record_spec_step(240.0, 2);  // 120 ms/tok == baseline * 1.20
    CHECK(!d.disable);
  }
  CHECK(!at.disabled());
}

void test_reset_is_clean_per_request() {
  SpecGateConfig cfg;
  cfg.enabled = true;
  cfg.warm_samples = 2;
  cfg.window = 3;
  cfg.min_samples = 3;
  cfg.slow_ratio = 1.20;
  SpecGate g(cfg);

  seed_baseline(g, 100.0, 2);
  for (int i = 0; i < 3; i++) g.record_spec_step(350.0, 2);
  CHECK(g.disabled());

  g.reset();
  CHECK(!g.disabled());
  CHECK(g.gating_active());
  CHECK(g.warming());
  CHECK(g.baseline_samples() == 0);
  CHECK(g.window_samples() == 0);
  CHECK_NEAR(g.baseline_ms_per_tok(), 0.0, 1e-12);
  CHECK(g.config().warm_samples == 2);

  // New request measures a fresh 200 ms/tok baseline: 150 ms/tok spec steps would have disabled against the old
  // 100 ms/tok baseline, but must stay enabled here.
  seed_baseline(g, 200.0, 2);
  CHECK_NEAR(g.baseline_ms_per_tok(), 200.0, 1e-12);
  for (int i = 0; i < 6; i++) {
    const auto d = g.record_spec_step(300.0, 2);  // 150 ms/tok <= 200 * 1.20
    CHECK(!d.disable);
    CHECK(!g.disabled());
    CHECK_NEAR(d.window_ms_per_tok, 150.0, 1e-12);
    CHECK_NEAR(d.baseline_ms_per_tok, 200.0, 1e-12);
  }
}

}  // namespace

int main() {
  test_env_defaults_and_warm_zero_disables_gating();
  test_baseline_excludes_cold_and_post_warm_fallbacks();
  test_slow_speculation_disables_after_min_samples();
  test_winning_speculation_stays_enabled();
  test_reset_is_clean_per_request();
  printf("test_spec_gate: all checks OK\n");
  return 0;
}
