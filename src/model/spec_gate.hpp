#pragma once
// Portable CPU-side per-request adaptive speculative decoding gate.
//
// Speculative decoding only pays off when drafter acceptance is high enough to offset wider verify steps. This gate
// measures a short K=1 decode baseline during request warm-up, then tracks a rolling window of timed speculative
// verify steps and requests disabling speculation for the rest of the request when the window's measured ms/token
// is clearly slower than the baseline.
//
// Policy:
//   - Disabled config or `warm_samples == 0`: the gate is inert (speculation stays unconditional; no baseline or
//     window accumulation, no disable decisions).
//   - Warm-up: the cold first K=1 decode step is skipped; the next `warm_samples` timed K=1 steps form the baseline.
//     Subsequent K=1 steps (post-warm propose() fallbacks) never alter the baseline.
//   - Window: the most recent `window` speculative verify steps (at least `min_samples`) are compared via
//     sum(step_ms) / sum(tokens) against `baseline_ms_per_tok * slow_ratio`.
//   - Latch: once disabled, the gate stays disabled until reset() (one fresh SpecGate per request).
//
// No Metal or Objective-C++ dependencies; compiled into `macseek_core` and tested on CPU via CTest (`cpu` label).
#include <array>

namespace ms::ds41 {

struct SpecGateConfig {
  bool enabled = false;     // opt-in master switch (MACSEEK_SPEC_ADAPT, default 0)
  int warm_samples = 2;     // timed K=1 baseline samples after the cold first step (0 disables gating)
  int window = 8;           // rolling window size of speculative verify steps
  int min_samples = 6;      // minimum speculative verify steps before a disable decision
  double slow_ratio = 1.20; // disable when window ms/tok > baseline ms/tok * slow_ratio
};

struct SpecGateDecision {
  bool disable = false;
  double window_ms_per_tok = 0.0;
  double baseline_ms_per_tok = 0.0;
};

class SpecGate {
 public:
  static constexpr int kMaxWarmSamples = 8;
  static constexpr int kMaxWindowSamples = 16;

  SpecGate() = default;
  explicit SpecGate(const SpecGateConfig& cfg);

  // Reads MACSEEK_SPEC_ADAPT (default 0, opt-in) and MACSEEK_SPEC_ADAPT_WARM (default 2, clamped 0..8).
  static SpecGateConfig config_from_env();

  const SpecGateConfig& config() const { return cfg_; }
  int effective_window() const;
  int effective_min_samples() const;

  // True when adaptive gating is active for this request (enabled && effective warm samples > 0).
  bool gating_active() const;
  // True while the request is still collecting timed K=1 baseline samples; caller must force K=1.
  bool warming() const;
  bool baseline_ready() const;
  bool disabled() const { return disabled_; }

  int baseline_samples() const { return baseline_samples_; }
  int window_samples() const { return window_samples_; }
  double baseline_ms_per_tok() const {
    return baseline_samples_ > 0 ? baseline_ms_ / (double)baseline_samples_ : 0.0;
  }

  // Record a K=1 decode step (warm-up or post-warm propose() fallback). Only accumulates the baseline while
  // warming(); `cold` marks the cold first decode step, which is skipped. Post-warm K=1 steps are ignored.
  void record_k1_step(double step_ms, bool cold);
  // Record one timed speculative verify step producing `tokens` accepted tokens (keep).
  SpecGateDecision record_spec_step(double step_ms, int tokens);
  // Clear all per-request accumulation and latches (the next request starts fresh).
  void reset();

 private:
  void clear_state();

  SpecGateConfig cfg_{};
  double baseline_ms_ = 0.0;
  int baseline_samples_ = 0;
  std::array<double, kMaxWindowSamples> win_ms_{};
  std::array<int, kMaxWindowSamples> win_tok_{};
  int window_pos_ = 0;
  int window_count_ = 0;
  int window_samples_ = 0;  // speculative steps observed since baseline became ready (capped at window)
  bool disabled_ = false;
};

}  // namespace ms::ds41
