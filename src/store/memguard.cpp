#include "store/memguard.hpp"

#include "core/env.hpp"

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#include <cstring>
#include <fstream>
#endif

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <limits>
#include <string_view>

namespace ms {

namespace {
constexpr uint64_t sat_add(uint64_t a, uint64_t b) {
  return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}
constexpr uint64_t sat_sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }
}  // namespace

namespace detail {
bool parse_meminfo_kb(std::string_view line, std::string_view key, uint64_t& kb) {
  if (!line.starts_with(key)) return false;
  line.remove_prefix(key.size());
  while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) line.remove_prefix(1);
  uint64_t val = 0;
  const char* begin = line.data();
  const char* end = begin + line.size();
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc{}) return false;
  if (ptr != end && *ptr != ' ' && *ptr != '\t' && *ptr != '\r') return false;
  kb = val;
  return true;
}
}  // namespace detail

MemStatus mem_status() {
  MemStatus m;
#ifdef __APPLE__
  size_t len = sizeof(m.total);
  sysctlbyname("hw.memsize", &m.total, &len, nullptr, 0);
  xsw_usage sw{}; len = sizeof sw;
  if (sysctlbyname("vm.swapusage", &sw, &len, nullptr, 0) == 0) { m.swap_total = sw.xsu_total; m.swap_used = sw.xsu_used; }
  vm_size_t page = 0; host_page_size(mach_host_self(), &page);
  vm_statistics64_data_t vs{}; mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &cnt) == KERN_SUCCESS) {
    m.free = (uint64_t)vs.free_count * page;
    m.inactive = (uint64_t)vs.inactive_count * page;
    m.speculative = (uint64_t)vs.speculative_count * page;
    m.purgeable = (uint64_t)vs.purgeable_count * page;
    m.file_backed = (uint64_t)vs.external_page_count * page;
    m.active = (uint64_t)vs.active_count * page;
    m.wired = (uint64_t)vs.wire_count * page;
    m.compressed = (uint64_t)vs.compressor_page_count * page;
  }
  m.available = m.free + m.inactive + m.speculative + m.purgeable;
  task_vm_info_data_t ti{}; cnt = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&ti, &cnt) == KERN_SUCCESS) {
    m.self_rss = ti.resident_size;
    m.self_footprint = ti.phys_footprint;
  }
#elif defined(__linux__)
  uint64_t swap_free = 0;
  bool has_avail = false;
  std::ifstream mi("/proc/meminfo");
  std::string line;
  while (std::getline(mi, line)) {
    uint64_t kb = 0;
    if (detail::parse_meminfo_kb(line, "MemTotal:", kb)) m.total = kb * 1024ull;
    else if (detail::parse_meminfo_kb(line, "MemFree:", kb)) m.free = kb * 1024ull;
    else if (detail::parse_meminfo_kb(line, "MemAvailable:", kb)) { m.available = kb * 1024ull; has_avail = true; }
    else if (detail::parse_meminfo_kb(line, "Inactive:", kb)) m.inactive = kb * 1024ull;
    else if (detail::parse_meminfo_kb(line, "Active:", kb)) m.active = kb * 1024ull;
    else if (detail::parse_meminfo_kb(line, "Cached:", kb)) m.file_backed = kb * 1024ull;
    else if (detail::parse_meminfo_kb(line, "SwapTotal:", kb)) m.swap_total = kb * 1024ull;
    else if (detail::parse_meminfo_kb(line, "SwapFree:", kb)) swap_free = kb * 1024ull;
  }
  if (!has_avail) m.available = m.free + m.inactive;
  m.swap_used = m.swap_total > swap_free ? (m.swap_total - swap_free) : 0;
  std::ifstream sm("/proc/self/statm");
  unsigned long long size_pages = 0, rss_pages = 0;
  if (sm >> size_pages >> rss_pages) {
    long page = sysconf(_SC_PAGESIZE);
    if (page > 0) {
      m.self_rss = (uint64_t)rss_pages * (uint64_t)page;
      m.self_footprint = m.self_rss;
    }
  }
#endif
  return m;
}

std::string MemStatus::str() const {
  char b[320];
  const double G = 1024.0 * 1024 * 1024;
  snprintf(b, sizeof b,
           "total %.1f GiB | avail %.1f (free %.1f inactive %.1f spec %.1f purg %.1f) | active %.1f wired %.1f "
           "compressed %.1f | swap %.2f/%.2f | self rss %.2f footprint %.2f",
           total / G, available / G, free / G, inactive / G, speculative / G, purgeable / G, active / G, wired / G,
           compressed / G, swap_used / G, swap_total / G, self_rss / G, self_footprint / G);
  return b;
}

uint64_t recommend_arena_bytes_for(const MemStatus& m, uint64_t planned_other, uint64_t headroom, uint64_t cap,
                                   uint64_t gpu_budget) {
  // Pages this process already owns are not in `available`; arena memory not yet touched is not counted either, so
  // the caller should ask BEFORE allocating the arena.
  uint64_t r = sat_sub(m.available, sat_add(headroom, planned_other));
  if (r > cap) r = cap;
  if (gpu_budget > 0) {
    const uint64_t budget_left = sat_sub(gpu_budget, sat_add(m.self_footprint, planned_other));
    if (r > budget_left) r = budget_left;
  }
  return r;
}

uint64_t recommend_arena_bytes(uint64_t planned_other, uint64_t headroom, uint64_t cap) {
  return recommend_arena_bytes_for(mem_status(), planned_other, headroom, cap);
}

bool swap_grew(const MemStatus& a, const MemStatus& b, uint64_t slack) { return b.swap_used > a.swap_used + slack; }

uint64_t settle_target_bytes(const MemStatus& ms0, const SettleConfig& cfg) {
  if (!cfg.adaptive) {
    return cfg.planned + cfg.headroom + cfg.cap;
  }
  uint64_t effective_cap = cfg.cap;
  if (cfg.gpu_budget > 0) {
    if (ms0.self_footprint < cfg.gpu_budget && cfg.planned < cfg.gpu_budget - ms0.self_footprint) {
      effective_cap = std::min(cfg.cap, cfg.gpu_budget - ms0.self_footprint - cfg.planned);
    } else {
      effective_cap = 0;
    }
  }
  return effective_cap + cfg.planned + cfg.headroom;
}

MemStatus settle_memory(const MemStatus& initial, const SettleConfig& cfg,
                        const std::function<MemStatus()>& probe_fn,
                        const std::function<void(int)>& sleep_fn,
                        int* probes_out) {
  int probes = 0;
  MemStatus ms = initial;
  const uint64_t target0 = settle_target_bytes(ms, cfg);
  if (ms.available >= target0) {
    if (probes_out) *probes_out = 0;
    return ms;
  }

  if (!cfg.adaptive) {
    for (int i = 0; i < cfg.legacy_max_probes; i++) {
      sleep_fn(cfg.legacy_interval_us);
      MemStatus m1 = probe_fn();
      probes++;
      const bool settled = m1.available <= ms.available || (m1.available - ms.available) < cfg.legacy_delta_bytes;
      ms = m1;
      if (settled && i >= cfg.legacy_min_probes - 1) break;
    }
    if (probes_out) *probes_out = probes;
    return ms;
  }

  int stable_count = 0;
  for (int i = 0; i < cfg.adaptive_max_probes; i++) {
    sleep_fn(cfg.adaptive_interval_us);
    MemStatus m1 = probe_fn();
    probes++;
    const uint64_t target_now = settle_target_bytes(m1, cfg);
    if (m1.available >= target_now) {
      ms = m1;
      break;
    }
    const bool stable = m1.available <= ms.available || (m1.available - ms.available) < cfg.adaptive_delta_bytes;
    if (stable) {
      stable_count++;
    } else {
      stable_count = 0;
    }
    ms = m1;
    if (stable_count >= cfg.adaptive_stable_needed) break;
  }
  if (probes_out) *probes_out = probes;
  return ms;
}

ArenaBudgetResult compute_arena_budget(const ArenaBudgetRequest& req) {
  ArenaBudgetResult res;
  res.model_working_set = req.model_working_set;
  res.host_allowed = sat_sub(req.mem.available, sat_add(req.headroom, req.planned_other));

  if (req.auto_arena) {
    if (req.explicit_gpu_budget > 0) {
      res.gpu_budget = req.explicit_gpu_budget;
      res.has_gpu_budget = true;
    } else if (req.recommended_working_set > 0) {
      res.gpu_budget = sat_sub(req.recommended_working_set, req.gpu_margin);
      res.has_gpu_budget = true;
    }
  } else {
    res.gpu_budget = req.explicit_gpu_budget > 0 ? req.explicit_gpu_budget : kLegacyGpuBudgetBytes;
    res.has_gpu_budget = true;
  }

  if (res.has_gpu_budget) {
    res.gpu_allowed = sat_sub(res.gpu_budget, sat_add(req.mem.self_footprint, req.planned_other));
  }

  if (req.explicit_arena > 0) {
    res.arena_bytes = req.explicit_arena;
    res.explicit_override = true;
    return res;
  }

  const uint64_t cap = req.auto_arena ? req.explicit_cap
                                      : (req.explicit_cap > 0 ? req.explicit_cap : kLegacyArenaCapBytes);

  uint64_t non_host_limit = std::numeric_limits<uint64_t>::max();
  if (cap > 0) non_host_limit = std::min(non_host_limit, cap);
  if (res.has_gpu_budget) non_host_limit = std::min(non_host_limit, res.gpu_allowed);
  if (req.auto_arena && req.model_working_set > 0) {
    non_host_limit = std::min(non_host_limit, req.model_working_set);
  }

  res.host_clamped = res.host_allowed < non_host_limit;

  uint64_t arena = res.host_allowed;
  if (cap > 0 && cap < arena) arena = cap;
  if (res.has_gpu_budget && res.gpu_allowed < arena) {
    arena = res.gpu_allowed;
    res.gpu_clamped = true;
  }
  if (req.auto_arena && req.model_working_set > 0 && req.model_working_set < arena) {
    arena = req.model_working_set;
    res.gpu_clamped = false;
    res.model_clamped = true;
  }
  res.arena_bytes = arena;
  return res;
}

ArenaBudgetRequest arena_budget_request_from_env(const MemStatus& mem, uint64_t recommended_working_set,
                                                 uint64_t model_working_set, double cli_arena_gb) {
  auto gb_to_bytes = [](double gb) -> uint64_t { return gb > 0.0 ? (uint64_t)(gb * 1073741824.0) : 0ull; };
  const bool auto_arena = env_int("MACSEEK_AUTO_ARENA", 0) != 0;
  ArenaBudgetRequest req;
  req.mem = mem;
  req.recommended_working_set = recommended_working_set;
  req.planned_other = gb_to_bytes(env_f("MACSEEK_PLANNED_GB", 2.0));
  req.headroom = gb_to_bytes(env_f("MACSEEK_HEADROOM_GB", 3.0));
  req.gpu_margin = gb_to_bytes(env_f("MACSEEK_GPU_MARGIN_GB", 1.0));
  req.explicit_cap = gb_to_bytes(env_f("MACSEEK_ARENA_CAP_GB", auto_arena ? 0.0 : 45.5));
  req.explicit_gpu_budget = gb_to_bytes(env_f("MACSEEK_GPU_BUDGET_GB", auto_arena ? 0.0 : 60.0));
  const double env_arena_gb = env_f("MACSEEK_ARENA_GB", 0.0);
  req.explicit_arena = cli_arena_gb > 0.0 ? gb_to_bytes(cli_arena_gb) : gb_to_bytes(env_arena_gb);
  req.model_working_set = model_working_set;
  req.auto_arena = auto_arena;
  return req;
}

}  // namespace ms
