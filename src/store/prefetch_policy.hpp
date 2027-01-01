#pragma once
// Slot-aware decode/verify prefetch policy and speculative vs bulk prefetch admission.
//
// Default mode (MACSEEK_PF_SLOT_AUTO=0, MACSEEK_PF_COUNT_INFLIGHT=0) keeps legacy IQ1_S-tuned values unchanged.
// Opt-in mode (MACSEEK_PF_SLOT_AUTO=1): when a layer's active slot size exceeds MACSEEK_PF_LARGE_SLOT_MB
// (default 12 MiB), e.g. 18.00 MiB MXFP4 slots, selects tighter speculative prefetch caps and early two-phase
// dispatch unless explicitly overridden by the corresponding MACSEEK_* environment variable. Smaller slots
// (e.g. ~6.66 MiB IQ1_S) stay on legacy defaults. The slot policy remains opt-in pending model-level
// MXFP4-T4 / IQ1_S benchmarks.
//
// MACSEEK_PF_COUNT_INFLIGHT=1 (opt-in; default 0) additionally counts active worker-executing prefetch
// requests against qdepth_cap.
//
// PrefetchMode::Bulk (used by prefill lookahead) bypasses the decode qdepth_cap unless
// MACSEEK_PF_BULK_QDEPTH_CAP is set to a positive integer (default 0).
#include "core/env.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>

namespace ms {

enum class PrefetchMode : uint8_t {
  Speculative = 0,
  Bulk = 1,
};

struct PrefetchEnvConfig {
  bool slot_auto = false;
  bool count_inflight = false;
  uint64_t large_slot_bytes = 12ull << 20;
  std::optional<int> pred_k;
  std::optional<int> pred_max_miss;
  std::optional<int> qdepth_cap;
  int bulk_qdepth_cap = 0;
  std::optional<bool> dec_late_pf;
  std::optional<bool> verify_late_pf;

  static std::optional<int> opt_env_int(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return std::nullopt;
    return (int)std::strtol(v, nullptr, 10);
  }

  static std::optional<bool> opt_env_bool(const char* name) {
    auto v = opt_env_int(name);
    if (!v.has_value()) return std::nullopt;
    return *v != 0;
  }

  static PrefetchEnvConfig from_env() {
    PrefetchEnvConfig c;
    c.slot_auto = env_int("MACSEEK_PF_SLOT_AUTO", 0) != 0;
    c.count_inflight = env_int("MACSEEK_PF_COUNT_INFLIGHT", 0) != 0;
    const double mb = env_f("MACSEEK_PF_LARGE_SLOT_MB", 12.0);
    c.large_slot_bytes = mb > 0.0 ? (uint64_t)(mb * (1024.0 * 1024.0)) : 0ull;
    c.pred_k = opt_env_int("MACSEEK_PRED_K");
    c.pred_max_miss = opt_env_int("MACSEEK_PRED_MAX_MISS");
    c.qdepth_cap = opt_env_int("MACSEEK_PF_QDEPTH_CAP");
    c.bulk_qdepth_cap = std::max(0, (int)env_int("MACSEEK_PF_BULK_QDEPTH_CAP", 0));
    c.dec_late_pf = opt_env_bool("MACSEEK_DEC_LATE_PF");
    c.verify_late_pf = opt_env_bool("MACSEEK_VERIFY_LATE_PF");
    return c;
  }
};

struct PrefetchPolicy {
  int pred_k = 8;
  int pred_max_miss = 0;
  int qdepth_cap = 0;
  int bulk_qdepth_cap = 0;
  bool dec_late_pf = true;
  bool verify_late_pf = true;
  bool large_slot_active = false;
};

inline PrefetchPolicy resolve_prefetch_policy(const PrefetchEnvConfig& env, uint64_t slot_bytes) {
  PrefetchPolicy p;
  p.large_slot_active = env.slot_auto && (slot_bytes > env.large_slot_bytes);
  if (p.large_slot_active) {
    p.pred_k = 6;
    p.pred_max_miss = 2;
    p.qdepth_cap = 4;
    p.dec_late_pf = false;
    p.verify_late_pf = false;
  }
  p.bulk_qdepth_cap = std::max(0, env.bulk_qdepth_cap);
  if (env.pred_k.has_value()) p.pred_k = *env.pred_k;
  if (env.pred_max_miss.has_value()) p.pred_max_miss = *env.pred_max_miss;
  if (env.qdepth_cap.has_value()) p.qdepth_cap = *env.qdepth_cap;
  if (env.dec_late_pf.has_value()) p.dec_late_pf = *env.dec_late_pf;
  if (env.verify_late_pf.has_value()) p.verify_late_pf = *env.verify_late_pf;
  return p;
}

// Effective prefetch admission count for a single prefetch() call given qdepth_cap, currently queued
// prefetch requests, and caller-provided max_issue.
// Returns:
//   0  if admission is blocked by qdepth_cap (caller must issue nothing),
//  <0  if unbounded (neither qdepth_cap nor max_issue applies),
//  >0  maximum number of new prefetch misses allowed in this call.
inline int prefetch_admit_limit(int qdepth_cap, int queued_prefetch_requests, int max_issue) {
  int lim = std::numeric_limits<int>::max();
  if (qdepth_cap > 0) {
    const int room = qdepth_cap - std::max(0, queued_prefetch_requests);
    if (room <= 0) return 0;
    lim = std::min(lim, room);
  }
  if (max_issue > 0) {
    lim = std::min(lim, max_issue);
  }
  return lim == std::numeric_limits<int>::max() ? -1 : lim;
}

// Effective qdepth cap for the requested prefetch mode: Speculative uses decode/verify qdepth_cap,
// while Bulk bypasses decode qdepth_cap unless bulk_qdepth_cap > 0.
inline int effective_prefetch_qdepth_cap(const PrefetchPolicy& pol, PrefetchMode mode) {
  return mode == PrefetchMode::Bulk ? pol.bulk_qdepth_cap : pol.qdepth_cap;
}

// Mode-aware prefetch admission count for a single prefetch() call.
inline int prefetch_admit_limit(const PrefetchPolicy& pol, PrefetchMode mode,
                                int pending_prefetch_requests, int max_issue) {
  return prefetch_admit_limit(effective_prefetch_qdepth_cap(pol, mode),
                              pending_prefetch_requests, max_issue);
}

}  // namespace ms
