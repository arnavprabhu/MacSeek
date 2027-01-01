#include "model/spec_gate.hpp"

#include <algorithm>
#include <cmath>

#include "core/env.hpp"

namespace ms::ds41 {

namespace {
int clamp_int(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}
}  // namespace

SpecGate::SpecGate(const SpecGateConfig& cfg) : cfg_(cfg) {
  cfg_.warm_samples = clamp_int(cfg_.warm_samples, 0, kMaxWarmSamples);
  cfg_.window = clamp_int(cfg_.window, 1, kMaxWindowSamples);
  cfg_.min_samples = clamp_int(cfg_.min_samples, 1, cfg_.window);
  if (!std::isfinite(cfg_.slow_ratio) || cfg_.slow_ratio <= 1.0) cfg_.slow_ratio = 1.20;
  clear_state();
}

SpecGateConfig SpecGate::config_from_env() {
  SpecGateConfig cfg;
  cfg.enabled = env_int("MACSEEK_SPEC_ADAPT", 0) != 0;
  cfg.warm_samples = clamp_int((int)env_int("MACSEEK_SPEC_ADAPT_WARM", 2), 0, kMaxWarmSamples);
  return cfg;
}

int SpecGate::effective_window() const {
  return clamp_int(cfg_.window, 1, kMaxWindowSamples);
}

int SpecGate::effective_min_samples() const {
  return clamp_int(cfg_.min_samples, 1, effective_window());
}

bool SpecGate::gating_active() const {
  return cfg_.enabled && clamp_int(cfg_.warm_samples, 0, kMaxWarmSamples) > 0;
}

bool SpecGate::warming() const {
  return gating_active() && !baseline_ready() && !disabled_;
}

bool SpecGate::baseline_ready() const {
  return baseline_samples_ >= clamp_int(cfg_.warm_samples, 0, kMaxWarmSamples);
}

void SpecGate::clear_state() {
  baseline_ms_ = 0.0;
  baseline_samples_ = 0;
  win_ms_.fill(0.0);
  win_tok_.fill(0);
  window_pos_ = 0;
  window_count_ = 0;
  window_samples_ = 0;
  disabled_ = false;
}

void SpecGate::reset() {
  clear_state();
}

void SpecGate::record_k1_step(double step_ms, bool cold) {
  // Only the explicit warm-up window feeds the baseline; warm=0 or disabled config never accumulates samples, and
  // post-warm propose() fallbacks (k <= 1) are ignored to avoid contaminating the measured baseline.
  if (!warming()) return;
  if (cold) return;  // skip the cold first decode step
  if (!std::isfinite(step_ms) || step_ms <= 0.0) return;
  baseline_ms_ += step_ms;
  baseline_samples_++;
}

SpecGateDecision SpecGate::record_spec_step(double step_ms, int tokens) {
  SpecGateDecision d;
  d.baseline_ms_per_tok = baseline_ms_per_tok();
  if (!gating_active()) return d;
  if (disabled_) {
    d.disable = true;
    return d;
  }
  if (!baseline_ready() || baseline_samples_ <= 0) return d;
  if (!std::isfinite(step_ms) || step_ms <= 0.0 || tokens <= 0) return d;

  const int win = effective_window();
  win_ms_[window_pos_] = step_ms;
  win_tok_[window_pos_] = tokens;
  window_pos_ = (window_pos_ + 1) % win;
  if (window_count_ < win) window_count_++;
  if (window_samples_ < win) window_samples_++;

  double sum_ms = 0.0;
  long sum_tok = 0;
  for (int i = 0; i < window_count_; i++) {
    sum_ms += win_ms_[i];
    sum_tok += win_tok_[i];
  }
  if (sum_tok <= 0) return d;

  const double spec_ms = sum_ms / (double)sum_tok;
  const double base_ms = baseline_ms_per_tok();
  d.window_ms_per_tok = spec_ms;
  d.baseline_ms_per_tok = base_ms;
  if (window_count_ < effective_min_samples()) return d;
  if (base_ms > 0.0 && spec_ms > base_ms * cfg_.slow_ratio) {
    d.disable = true;
    disabled_ = true;
  }
  return d;
}

}  // namespace ms::ds41
