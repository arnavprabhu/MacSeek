#include "app/model_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "core/env.hpp"
#include "core/timer.hpp"
#include "model/telemetry.hpp"
#include "sample/sampling.hpp"
#include "store/engram.hpp"
#include "store/experts.hpp"
#include "store/memguard.hpp"
#include "store/weights.hpp"
#include "tok/json.hpp"

namespace ms {

using server::Finish;
using server::GenParams;

namespace {

bool prefix_write_ids(const std::string& path, const std::vector<int32_t>& toks) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return false;
  if (!toks.empty()) f.write((const char*)toks.data(), (std::streamsize)(toks.size() * sizeof(int32_t)));
  return (bool)f;
}

bool prefix_read_ids(const std::string& path, std::vector<int32_t>& toks) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const std::streampos sz = f.tellg();
  if (sz < 0 || (sz % (std::streampos)sizeof(int32_t)) != 0) return false;
  const size_t n = (size_t)sz / sizeof(int32_t);
  toks.resize(n);
  f.seekg(0, std::ios::beg);
  if (n && !f.read((char*)toks.data(), (std::streamsize)sz)) return false;
  return true;
}

int64_t prefix_file_stamp(std::filesystem::file_time_type t) {
  return (int64_t)std::chrono::duration_cast<std::chrono::seconds>(t.time_since_epoch()).count();
}

int64_t prefix_now_stamp() {
  return prefix_file_stamp(std::filesystem::file_time_type::clock::now());
}

}  // namespace

ModelBackend::ModelBackend(const tok::Tokenizer& t, std::string id) : tok_(t), id_(std::move(id)) {
  m_ = std::make_unique<ds41::Model>();
  spec_k_ = std::clamp<int>((int)env_int("MACSEEK_SPEC", 8), 0, 8);
  if (spec_k_ < 2) spec_k_ = 0;
  if (spec_k_ >= 2) {
    m_->warmup_verify(spec_k_);
    ds41::SpecDrafter::Options so; so.max_k = spec_k_;
    drafter_ = std::make_unique<ds41::SpecDrafter>(so, &tok_);
  }
  max_ctx_ = m_->max_pos();
  assistant_id_ = tok_.find_token("<｜Assistant｜>");
  for (int32_t i = 0; i < tok_.n_vocab(); i++)
    if (tok_.is_eog(i)) eog_.push_back(i);
  sampler_ = sample::CpuSampler(m_->config().vocab, eog_);
  m_->set_progress([this](int done, int /*total*/) {
    std::lock_guard<std::mutex> g(smu_);
    pf_done_ = std::clamp(pf_base_offset_ + done, 0, pf_total_);
  });
  prefix_init();
}

void ModelBackend::prefix_init() {
  prefix_enabled_ = env_int("MACSEEK_PREFIX_CACHE", 1) != 0;
  if (!prefix_enabled_) return;
  prefix_dir_ = env_str("MACSEEK_PREFIX_CACHE_DIR", "");
  if (prefix_dir_.empty()) {
    const char* home = getenv("HOME");
    prefix_dir_ = (home && *home) ? std::string(home) + "/Library/Caches/MacSeek/prefix" : "/tmp/macseek-prefix";
  }
  prefix_max_bytes_ =
      (uint64_t)std::max<long>(1, env_int("MACSEEK_PREFIX_CACHE_MAX_MB", 1024)) * 1024ull * 1024ull;
  prefix_max_entries_ = (size_t)std::max<long>(1, env_int("MACSEEK_PREFIX_CACHE_MAX_ENTRIES", 6));
  std::error_code ec;
  std::filesystem::create_directories(prefix_dir_, ec);
  if (ec) {
    fprintf(stderr, "serve: prefix cache disabled (%s: %s)\n", prefix_dir_.c_str(), ec.message().c_str());
    prefix_enabled_ = false;
    return;
  }
  prefix_entries_.clear();
  for (const auto& de : std::filesystem::directory_iterator(prefix_dir_, ec)) {
    if (ec) break;
    if (!de.is_regular_file(ec)) continue;
    const auto p = de.path();
    if (p.extension() != ".state") continue;
    const auto ids = p.parent_path() / (p.stem().string() + ".ids");
    std::vector<int32_t> toks;
    if (!prefix_read_ids(ids.string(), toks) || toks.empty()) continue;
    std::error_code e2;
    const auto sz = std::filesystem::file_size(p, e2);
    if (e2) continue;
    e2.clear();
    const auto mt = std::filesystem::last_write_time(p, e2);
    PrefixEntry e;
    e.state_path = p.string();
    e.ids_path = ids.string();
    e.tokens = std::move(toks);
    e.bytes = (uint64_t)sz;
    e.stamp = e2 ? 0 : prefix_file_stamp(mt);
    prefix_entries_.push_back(std::move(e));
  }
  std::sort(prefix_entries_.begin(), prefix_entries_.end(),
            [](const PrefixEntry& a, const PrefixEntry& b) { return a.stamp > b.stamp; });
  prefix_prune();
  if (!prefix_entries_.empty())
    fprintf(stderr, "serve: prefix cache: %zu snapshot(s) loaded from %s\n", prefix_entries_.size(),
            prefix_dir_.c_str());
}

int ModelBackend::prefix_best(const std::vector<int32_t>& prompt, size_t& best_len) const {
  int best = -1;
  best_len = 0;
  for (size_t i = 0; i < prefix_entries_.size(); i++) {
    const auto& t = prefix_entries_[i].tokens;
    if (t.size() <= best_len || t.size() >= prompt.size()) continue;
    if (std::equal(t.begin(), t.end(), prompt.begin())) {
      best = (int)i;
      best_len = t.size();
    }
  }
  return best;
}

bool ModelBackend::prefix_restore(int idx) {
  if (idx < 0 || (size_t)idx >= prefix_entries_.size()) return false;
  const PrefixEntry& e = prefix_entries_[(size_t)idx];
  if (!m_->load_state(e.state_path)) return false;
  if (m_->pos() != (int)e.tokens.size()) {
    reset_kv_state();
    return false;
  }
  hist_ = e.tokens;
  context_used_.store(hist_.size(), std::memory_order_relaxed);
  hist_imgs_.clear();
  ckpt_.reset();
  ckpt_toks_.clear();
  ckpt_imgs_.clear();
  prefix_touch(idx);
  fprintf(stderr, "serve: prefix cache: restored %zu tokens from %s\n", hist_.size(),
          std::filesystem::path(e.state_path).filename().string().c_str());
  return true;
}

void ModelBackend::prefix_touch(int idx) {
  if (idx < 0 || (size_t)idx >= prefix_entries_.size()) return;
  prefix_entries_[(size_t)idx].stamp = prefix_now_stamp();
  std::error_code ec;
  std::filesystem::last_write_time(prefix_entries_[(size_t)idx].state_path,
                                   std::filesystem::file_time_type::clock::now(), ec);
}

void ModelBackend::prefix_save(const std::vector<int32_t>& tokens, bool has_images) {
  if (!prefix_enabled_ || has_images || tokens.empty()) return;
  if (m_->pos() != (int)tokens.size()) return;
  for (const auto& e : prefix_entries_)
    if (e.tokens == tokens) return;
  std::error_code ec;
  std::filesystem::create_directories(prefix_dir_, ec);
  if (ec) return;
  uint64_t h = 1469598103934665603ull;
  for (int32_t t : tokens) h = (h ^ (uint64_t)(uint32_t)t) * 1099511628211ull;
  h ^= (uint64_t)tokens.size() * 0x9E3779B97F4A7C15ull;
  const int64_t ms =
      (int64_t)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
          .count();
  char suffix[112];
  snprintf(suffix, sizeof(suffix), "snap_%lld_%zu_%016llx", (long long)ms, tokens.size(), (unsigned long long)h);
  const std::string base = prefix_dir_ + "/" + suffix;
  const std::string state_path = base + ".state";
  const std::string ids_path = base + ".ids";
  const std::string state_tmp = state_path + ".part";
  const std::string ids_tmp = ids_path + ".part";
  if (!m_->save_state(state_tmp) || !prefix_write_ids(ids_tmp, tokens)) {
    std::error_code e2;
    std::filesystem::remove(state_tmp, e2);
    std::filesystem::remove(ids_tmp, e2);
    fprintf(stderr, "serve: prefix cache: save failed (%s)\n", base.c_str());
    return;
  }
  std::filesystem::rename(state_tmp, state_path, ec);
  if (ec) {
    std::error_code e2;
    std::filesystem::remove(state_tmp, e2);
    std::filesystem::remove(ids_tmp, e2);
    fprintf(stderr, "serve: prefix cache: rename failed (%s)\n", state_path.c_str());
    return;
  }
  std::filesystem::rename(ids_tmp, ids_path, ec);
  if (ec) {
    std::error_code e2;
    std::filesystem::remove(state_path, e2);
    std::filesystem::remove(ids_tmp, e2);
    return;
  }
  std::error_code e2;
  const auto sz = std::filesystem::file_size(state_path, e2);
  PrefixEntry e;
  e.state_path = state_path;
  e.ids_path = ids_path;
  e.tokens = tokens;
  e.bytes = e2 ? 0 : (uint64_t)sz;
  e.stamp = prefix_now_stamp();
  prefix_entries_.insert(prefix_entries_.begin(), std::move(e));
  prefix_prune();
  fprintf(stderr, "serve: prefix cache: saved %zu tokens (%.1f MB)\n", tokens.size(),
          e2 ? 0.0 : (double)sz / 1048576.0);
}

void ModelBackend::prefix_prune() {
  for (;;) {
    uint64_t total = 0;
    for (const auto& e : prefix_entries_) total += e.bytes;
    if (prefix_entries_.size() <= 1) break;
    if (total <= prefix_max_bytes_ && prefix_entries_.size() <= prefix_max_entries_) break;
    size_t oldest = 0;
    for (size_t i = 1; i < prefix_entries_.size(); i++)
      if (prefix_entries_[i].stamp < prefix_entries_[oldest].stamp) oldest = i;
    std::error_code ec;
    std::filesystem::remove(prefix_entries_[oldest].state_path, ec);
    std::filesystem::remove(prefix_entries_[oldest].ids_path, ec);
    prefix_entries_.erase(prefix_entries_.begin() + (long)oldest);
  }
}

server::GenStats ModelBackend::last_stats() const {
  std::lock_guard<std::mutex> g(smu_);
  return last_;
}

server::GenError ModelBackend::last_error() const {
  std::lock_guard<std::mutex> g(smu_);
  return last_err_;
}

std::string ModelBackend::status_json() const {
  LayerStats cs;
  uint64_t arena_bytes = 0;
  int arena_slots = 0, arena_pinned = 0;
  bool arena_resident = false;
  bool has_engram = false;
  EngramStats est{};
  bool has_mem = false;
  MemStatus mem_cur{};
  MemStatus mem_base{};
  bool mem_press = false;
  ds41::VisionStats vst{};
  if (m_) {
    const ExpertCache& ec = m_->experts();
    cs = ec.total_stats();
    arena_bytes = ec.arena_bytes();
    arena_slots = ec.n_slots();
    arena_pinned = ec.n_pinned();
    arena_resident = ec.arena_resident();
    if (const EngramFetcher* ef = m_->engram()) {
      est = ef->stats();
      has_engram = true;
    }
    if (const ds41::VisionEncoder* ve = m_->vision()) {
      vst.loaded = true;
      vst.proj_dim = ve->proj_dim();
      vst.max_image_tokens = ve->max_image_tokens();
    }
    {
      std::lock_guard<std::mutex> mg(mem_mu_);
      const auto now = std::chrono::steady_clock::now();
      if (!mem_cached_valid_ || (now - mem_cached_at_) >= std::chrono::seconds(1)) {
        mem_cached_ = mem_status();
        mem_cached_at_ = now;
        mem_cached_valid_ = true;
      }
      mem_cur = mem_cached_;
    }
    mem_base = m_->mem_base();
    mem_press = m_->mem_pressure();
    has_mem = true;
  }
  std::lock_guard<std::mutex> g(smu_);
  json::Value r = json::Value::object();
  r.set("model", json::Value(id_));
  r.set("phase", json::Value(phase_));
  r.set("prefill_done", json::Value((long long)pf_done_));
  r.set("prefill_total", json::Value((long long)pf_total_));
  r.set("generated", json::Value((long long)gen_n_));
  r.set("decode_tok_s", json::Value(ds41::compute_decode_tok_s(gen_n_, gen_ms_)));
  r.set("context_used", json::Value((long long)context_used_.load(std::memory_order_relaxed)));
  r.set("context_max", json::Value((long long)max_ctx_));
  r.set("requests", json::Value(requests_));
  json::Value l = json::Value::object();
  l.set("prompt_n", json::Value((long long)last_.prompt_n));
  l.set("cache_n", json::Value((long long)last_.cached_n));
  l.set("prompt_ms", json::Value(last_.prompt_ms));
  l.set("predicted_n", json::Value((long long)last_.predicted_n));
  l.set("predicted_ms", json::Value(last_.predicted_ms));
  r.set("last", std::move(l));
  json::Value c = json::Value::object();
  c.set("hits", json::Value((long long)cs.hits));
  c.set("misses", json::Value((long long)cs.misses));
  c.set("hit_rate", json::Value(cs.hit_rate()));
  c.set("inflight_hits", json::Value((long long)cs.inflight_hits));
  c.set("evictions", json::Value((long long)cs.evictions));
  c.set("prefetch_issued", json::Value((long long)cs.prefetch_issued));
  c.set("prefetch_used", json::Value((long long)cs.prefetch_used));
  r.set("cache", std::move(c));
  json::Value a = json::Value::object();
  a.set("bytes", json::Value((long long)arena_bytes));
  a.set("slots", json::Value((long long)arena_slots));
  a.set("pinned", json::Value((long long)arena_pinned));
  a.set("resident", json::Value(arena_resident));
  r.set("arena", std::move(a));
  json::Value io = json::Value::object();
  io.set("bytes_read", json::Value((long long)cs.bytes_read));
  io.set("stream_bytes", json::Value((long long)cs.stream_bytes));
  io.set("stall_ms", json::Value(cs.stall_ms));
  r.set("io", std::move(io));
  json::Value sp = json::Value::object();
  sp.set("enabled", json::Value(spec_k_ >= 2 && (bool)drafter_));
  sp.set("active", json::Value(spec_active_));
  sp.set("k", json::Value((long long)spec_k_));
  sp.set("steps", json::Value((long long)spec_steps_));
  sp.set("drafts_accepted", json::Value((long long)drafts_acc_));
  sp.set("drafts_proposed", json::Value((long long)drafts_prop_));
  r.set("spec", std::move(sp));
  vst.last_images = vision_last_images_;
  vst.last_tokens = vision_last_tokens_;
  vst.last_encode_ms = vision_last_encode_ms_;
  vst.total_images = vision_total_images_;
  vst.total_encode_ms = vision_total_encode_ms_;
  r.set("vision", ds41::build_vision_stats_json(vst));
  if (has_engram) r.set("engram", ds41::build_engram_stats_json(est));
  if (has_mem) r.set("memory", ds41::build_memory_stats_json(mem_cur, mem_base, mem_press));
  return r.dump();
}

json::Value ModelBackend::props_extra() const {
  if (!m_) return json::Value();
  ds41::EngramPropsInfo einfo;
  const ds41::EngramPropsInfo* einfo_ptr = nullptr;
  if (const EngramFetcher* ef = m_->engram()) {
    einfo.external = m_->engram_external();
    einfo.filename = m_->engram_filename();
    einfo.type = type_name(ef->type());
    einfo.cache_bytes = ef->options().cache_bytes;
    einfo.mode = engram_mode_name(ef->options().mode);
    einfo.threads = ef->options().threads;
    einfo.nocache = ef->options().nocache;
    einfo.row_bytes = ef->row_bytes();
    einfo.n_rows = ef->n_rows();
    einfo_ptr = &einfo;
  }
  ds41::DenseWeightsInfo dinfo;
  const ds41::DenseWeightsInfo* dinfo_ptr = nullptr;
  if (const Weights* w = m_->weights()) {
    dinfo.bytes = w->bytes();
    dinfo.arena_bytes = w->arena_bytes();
    dinfo.locked = w->locked();
    dinfo.token_embd_resident = w->has_token_embd();
    dinfo_ptr = &dinfo;
  }
  return ds41::build_props_telemetry(m_->quant_profile(), einfo_ptr, dinfo_ptr);
}

server::BackendCapabilities ModelBackend::capabilities() const {
  server::BackendCapabilities c;
  c.spec_k = spec_k_;
  if (const ds41::VisionEncoder* ve = m_ ? m_->vision() : nullptr) {
    const auto& lim = ve->limits();
    c.vision_loaded = true;
    c.max_images_per_request = lim.max_images_per_request;
    c.max_image_edge = lim.max_image_edge;
    c.max_image_pixels = lim.max_image_pixels;
    c.max_request_pixels = lim.max_request_pixels;
    c.max_image_bytes = lim.max_image_bytes;
  }
  return c;
}

static bool is_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {   // a is a prefix of b
  return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
}

void ModelBackend::reset_kv_state() {
  if (m_) m_->reset();
  ckpt_.reset();
  ckpt_toks_.clear();
  ckpt_imgs_.clear();
  hist_.clear();
  context_used_.store(0, std::memory_order_relaxed);
  hist_imgs_.clear();
}

bool ModelBackend::prepare_images(const std::vector<json::Value>& image_blocks,
                                  const std::vector<int32_t>& raw_ids,
                                  std::vector<int32_t>& expanded_ids,
                                  std::vector<server::ImageAttachment>& out_atts,
                                  std::string* err,
                                  int* http_status) {
  if (image_blocks.empty()) {
    expanded_ids = raw_ids;
    out_atts.clear();
    return true;
  }
  struct PhaseGuard {
    std::mutex& mu;
    std::string& phase;
    int& inflight;
    ~PhaseGuard() {
      std::lock_guard<std::mutex> g(mu);
      if (inflight > 0) inflight--;
      if (inflight == 0 && phase == "vision_encoding") phase = "idle";
    }
  };
  {
    std::lock_guard<std::mutex> g(smu_);
    vision_inflight_++;
    if (phase_ == "idle") phase_ = "vision_encoding";
  }
  PhaseGuard guard{smu_, phase_, vision_inflight_};
  Timer tv;
  const bool ok = server::prepare_multimodal_images(m_->vision(), m_->config().dim, image_blocks, raw_ids, expanded_ids,
                                                    out_atts, err, http_status);
  if (ok) {
    const double enc_ms = tv.ms();
    int total_toks = 0;
    for (const auto& att : out_atts) total_toks += att.n_tokens;
    std::lock_guard<std::mutex> g(smu_);
    vision_last_images_ = (int)out_atts.size();
    vision_last_tokens_ = total_toks;
    vision_last_encode_ms_ = enc_ms;
    vision_total_images_ += (long long)out_atts.size();
    vision_total_encode_ms_ += enc_ms;
  }
  return ok;
}

bool ModelBackend::inspect_image_header(const uint8_t* bytes, size_t len, int& width, int& height,
                                        std::string* err, int* http_status) const {
  if (http_status) *http_status = 400;
  width = 0;
  height = 0;
  const ds41::VisionEncoder* ve = m_ ? m_->vision() : nullptr;
  if (!ve) {
    if (err) {
      *err = "vision projector (mmproj) is not loaded; place mmproj-*.gguf in the model folder or set MACSEEK_MMPROJ";
    }
    return false;
  }
  if (!ve->validate_for_model_dim(m_->config().dim, err)) {
    return false;
  }
  bool over_budget = false;
  if (!ve->inspect_image_header(bytes, len, width, height, err, &over_budget)) {
    if (over_budget && http_status) *http_status = 413;
    return false;
  }
  return true;
}

bool ModelBackend::count_image_tokens(int width, int height, int& out_tokens,
                                      std::string* err, int* http_status) const {
  if (http_status) *http_status = 400;
  out_tokens = 0;
  const ds41::VisionEncoder* ve = m_ ? m_->vision() : nullptr;
  if (!ve) {
    if (err) {
      *err = "vision projector (mmproj) is not loaded; place mmproj-*.gguf in the model folder or set MACSEEK_MMPROJ";
    }
    return false;
  }
  if (!ve->validate_for_model_dim(m_->config().dim, err)) {
    return false;
  }
  if (width <= 0 || height <= 0) {
    if (err) *err = "image dimensions must be positive";
    return false;
  }
  const auto& lim = ve->limits();
  if (width > lim.max_image_edge || height > lim.max_image_edge ||
      (uint64_t)width > lim.max_image_pixels / (uint64_t)height) {
    if (http_status) *http_status = 413;
    if (err) {
      *err = "image dimensions (" + std::to_string(width) + "x" + std::to_string(height) +
             ") exceed vision budget (" + std::to_string(lim.max_image_edge) + " max edge, " +
             std::to_string(lim.max_image_pixels) + " max pixels)";
    }
    return false;
  }
  int n_llm_h = 0, n_llm_w = 0, best_h = 0, best_w = 0;
  ve->plan_grid(width, height, n_llm_h, n_llm_w, best_h, best_w);
  out_tokens = n_llm_h * (n_llm_w + 1) + 2;
  return true;
}

Finish ModelBackend::generate(const std::vector<int32_t>& prompt, const GenParams& p,
                              const std::function<bool(int32_t)>& emit) {
  {
    std::lock_guard<std::mutex> g(smu_);
    requests_++; phase_ = "prefill"; pf_done_ = 0; pf_total_ = 0; pf_base_offset_ = 0; gen_n_ = 0; gen_ms_ = 0;
    spec_active_ = false; spec_steps_ = 0; drafts_acc_ = 0; drafts_prop_ = 0;
    last_ = server::GenStats{};
    last_.prompt_n = (int)prompt.size();
    last_err_ = server::GenError{};
  }
  auto set_error = [&](int status, const char* type, std::string msg, std::string code = "") {
    std::lock_guard<std::mutex> g(smu_);
    phase_ = vision_inflight_ > 0 ? "vision_encoding" : "idle";
    last_err_.http_status = status;
    last_err_.type = type;
    last_err_.code = std::move(code);
    last_err_.message = std::move(msg);
  };
  auto set_error_if_empty = [&](int status, const char* type, std::string msg, std::string code = "") {
    std::lock_guard<std::mutex> g(smu_);
    phase_ = vision_inflight_ > 0 ? "vision_encoding" : "idle";
    if (last_err_.message.empty()) {
      last_err_.http_status = status;
      last_err_.type = type;
      last_err_.code = std::move(code);
      last_err_.message = std::move(msg);
    }
  };
  if (prompt.empty()) {
    set_error(400, "invalid_request_error", "prompt must not be empty");
    return Finish::Error;
  }
  if ((int)prompt.size() >= max_ctx_) {
    std::string msg = "prompt of " + std::to_string(prompt.size()) +
                      " tokens exceeds maximum context length (" + std::to_string(max_ctx_) + ")";
    fprintf(stderr, "serve: %s\n", msg.c_str());
    set_error(400, "invalid_request_error", std::move(msg), "context_length_exceeded");
    return Finish::Error;
  }
  if (p.max_tokens <= 0) {
    set_error(400, "invalid_request_error", "max_tokens must be >= 1");
    return Finish::Error;
  }
  if (p.has_seed) rng_.seed(p.seed);
  auto prefix_imgs_match = [&](size_t plen, const std::vector<ImgMeta>& prev) -> bool {
    for (const auto& cur : p.images) {
      if ((size_t)cur.start < plen && plen < (size_t)((int64_t)cur.start + (int64_t)cur.n_tokens)) return false;
    }
    size_t k = 0;
    for (const auto& cur : p.images) {
      if ((size_t)cur.start >= plen) break;
      if (k >= prev.size()) return false;
      const auto& om = prev[k++];
      if (om.start != cur.start || om.n_tokens != cur.n_tokens || om.lo != cur.hash_lo || om.hi != cur.hash_hi)
        return false;
    }
    if (k < prev.size() && (size_t)prev[k].start < plen) return false;
    return true;
  };
  auto to_img_meta = [&](size_t limit) {
    std::vector<ImgMeta> out;
    for (const auto& cur : p.images) {
      if ((size_t)((int64_t)cur.start + (int64_t)cur.n_tokens) <= limit)
        out.push_back(ImgMeta{cur.start, cur.n_tokens, cur.hash_lo, cur.hash_hi});
    }
    return out;
  };
  auto slice_vl = [&](int seg_off, int seg_len, std::vector<ds41::VlSpan>& sp) -> bool {
    std::string vl_err;
    if (!server::slice_image_attachments(p.images, seg_off, seg_len, m_->config().dim, sp, &vl_err)) {
      fprintf(stderr, "serve: %s\n", vl_err.c_str());
      set_error(500, "server_error", vl_err.empty() ? "failed to slice image attachments" : vl_err);
      return false;
    }
    return true;
  };

  // reuse the longest cached prefix: the live state (previous prompt + reply) or the rollback checkpoint taken at the
  // previous prompt's cut point (chat templates drop earlier reasoning, so the live state often diverges)
  size_t live = (is_prefix(hist_, prompt) && hist_.size() < prompt.size() && prefix_imgs_match(hist_.size(), hist_imgs_))
                    ? hist_.size()
                    : 0;
  size_t ck = (ckpt_ && is_prefix(ckpt_toks_, prompt) && ckpt_toks_.size() < prompt.size() &&
               prefix_imgs_match(ckpt_toks_.size(), ckpt_imgs_))
                  ? ckpt_toks_.size()
                  : 0;
  // A disk snapshot (text-only) can survive restarts and conversation switches. Use it only when its token prefix
  // is strictly longer than the in-memory live state / rollback checkpoint.
  size_t disk = 0;
  int disk_idx = -1;
  if (prefix_enabled_ && p.images.empty()) disk_idx = prefix_best(prompt, disk);
  size_t cached = 0;
  if (live > 0 && live >= ck && live >= disk) {
    cached = live;
  } else if (disk > 0 && disk > ck && disk_idx >= 0) {
    if (prefix_restore(disk_idx)) {
      cached = disk;
    } else {
      reset_kv_state();
    }
  } else if (ck > 0 && m_->rollback(*ckpt_)) {
    hist_ = ckpt_toks_;
    context_used_.store(hist_.size(), std::memory_order_relaxed);
    hist_imgs_ = ckpt_imgs_;
    cached = ck;
  } else {
    reset_kv_state();
  }
  {
    std::lock_guard<std::mutex> g(smu_);
    pf_done_ = 0;
    pf_total_ = (int)(prompt.size() - cached);
    pf_base_offset_ = 0;
  }
  const int V = m_->config().vocab;
  const bool gpu_sampling = env_int("MACSEEK_GPU_SAMPLING", 1) != 0;
  const sample::SamplingPlan splan = sample::plan_sampling(p, gpu_sampling);
  const bool need_cpu_logits = splan.mode == sample::SamplingMode::CpuLogits;
  const bool gpu_greedy = splan.mode == sample::SamplingMode::GpuGreedy;
  const bool gpu_gumbel = splan.mode == sample::SamplingMode::GpuGumbel;
  const bool gpu_topk = splan.mode == sample::SamplingMode::GpuTopK;

  auto sample_from_topk = [&](const ds41::TopKOut& tk) -> int32_t {
    int32_t tok = -1;
    if (sample::try_sample_from_topk(tk, V, p, rng_, &tok)) return tok;
    const float* last_lg = m_->last_logits();
    if (last_lg) return sampler_.sample_logits(last_lg, V, p, rng_);
    return (int32_t)tk.ids[0];
  };

  std::vector<float> lg;
  if (need_cpu_logits) lg.resize(V);
  ds41::TopKOut tk_out;
  int32_t first_tok = -1;
  const int gpu_k = splan.gpu_k;
  auto run_tail_prefill = [&](int seg_off, int len) -> bool {
    const int32_t* ptr = prompt.data() + seg_off;
    std::vector<ds41::VlSpan> vsp;
    if (!slice_vl(seg_off, len, vsp)) return false;
    const ds41::VlSpan* vp = vsp.empty() ? nullptr : vsp.data();
    const int vn = (int)vsp.size();
    if (need_cpu_logits) {
      if (m_->prefill(ptr, len, nullptr, lg.data(), vp, vn) < 0) return false;
    } else if (gpu_topk) {
      if (m_->prefill_topk(ptr, len, gpu_k, (float)p.temperature, tk_out, vp, vn) < 0) return false;
      first_tok = sample_from_topk(tk_out);
    } else if (gpu_gumbel) {
      first_tok = m_->prefill(ptr, len, nullptr, nullptr, vp, vn, (float)p.temperature, rng_());
      if (first_tok < 0) return false;
    } else {
      first_tok = m_->prefill(ptr, len, nullptr, nullptr, vp, vn);
      if (first_tok < 0) return false;
    }
    return true;
  };

  Timer tp;
  // Snapshot point: right after the last <｜Assistant｜> of the prompt. The next turn re-renders this assistant turn
  // with its reply (and without the generation prompt's <think>), so everything up to here is shared; the live
  // state (which also holds the generated reasoning) usually is not.
  size_t cut = 0;
  if (assistant_id_ >= 0)
    for (size_t i = prompt.size(); i-- > 0;) if (prompt[i] == assistant_id_) { cut = i + 1; break; }
  if (cut > cached && cut < prompt.size()) {
    std::vector<ds41::VlSpan> vsp;
    if (!slice_vl((int)cached, (int)(cut - cached), vsp)) {
      reset_kv_state();
      return Finish::Error;
    }
    if (m_->prefill(prompt.data() + cached, (int)(cut - cached), nullptr, nullptr,
                    vsp.empty() ? nullptr : vsp.data(), (int)vsp.size()) < 0) {
      reset_kv_state();
      set_error_if_empty(500, "server_error", "prefill failed");
      return Finish::Error;
    }
    ckpt_ = m_->checkpoint();
    ckpt_toks_.assign(prompt.begin(), prompt.begin() + cut);
    ckpt_imgs_ = to_img_meta(cut);
    // Persist the shared chat-template cut point so a restart or conversation switch can skip most of the prefill.
    prefix_save(ckpt_toks_, !p.images.empty());
    {
      std::lock_guard<std::mutex> g(smu_);
      pf_base_offset_ += (int)(cut - cached);
      pf_done_ = std::min(pf_total_, pf_base_offset_);
    }
    if (!run_tail_prefill((int)cut, (int)(prompt.size() - cut))) {
      reset_kv_state();
      set_error_if_empty(500, "server_error", "prefill failed");
      return Finish::Error;
    }
  } else {
    if (!run_tail_prefill((int)cached, (int)(prompt.size() - cached))) {
      reset_kv_state();
      set_error_if_empty(500, "server_error", "prefill failed");
      return Finish::Error;
    }
    if (cut == 0) { ckpt_ = m_->checkpoint(); ckpt_toks_ = prompt; ckpt_imgs_ = to_img_meta(prompt.size()); }
  }
  const double pf_ms = tp.ms();
  hist_ = prompt;
  context_used_.store(hist_.size(), std::memory_order_relaxed);
  hist_imgs_ = to_img_meta(prompt.size());
  if (cut == 0) prefix_save(prompt, !hist_imgs_.empty());
  if (need_cpu_logits) sampler_.begin_request(hist_, p);
  {
    std::lock_guard<std::mutex> g(smu_);
    last_.cached_n = (int)cached;
    last_.prompt_ms = pf_ms;
    phase_ = "decode";
  }
  fprintf(stderr, "serve: prompt %zu tokens (%zu cached) prefill %.0f ms\n", prompt.size(), cached, pf_ms);
  std::vector<int32_t> gen;
  Finish fin = Finish::Length;
  int32_t next_gpu_tok = first_tok;
  const bool use_spec = gpu_greedy && spec_k_ >= 2 && (bool)drafter_;
  if (use_spec) {
    const size_t ckpt_pos = (cut > 0 && cut <= prompt.size()) ? cut : prompt.size();
    drafter_->sync_prompt(prompt.data(), prompt.size(), ckpt_pos);
  } else if (drafter_) {
    drafter_->clear_checkpoint();
  }
  {
    std::lock_guard<std::mutex> g(smu_);
    spec_active_ = use_spec;
  }
  Timer td;
  bool decode_started = false;
  int decode_steps_done = 0;
  float last_m = -1.f;
  int spec_steps = 0;
  long drafts_acc = 0, drafts_prop = 0;
  const int max_tokens = std::max(0, p.max_tokens);
  while ((int)gen.size() < max_tokens) {
    int32_t t = need_cpu_logits ? sampler_.sample(lg, p, rng_) : next_gpu_tok;
    gen.push_back(t);
    const bool eog = tok_.is_eog(t);
    {
      std::lock_guard<std::mutex> g(smu_);
      gen_n_ = (int)gen.size();
      gen_ms_ = decode_steps_done > 0 ? td.ms() : 0.0;
      last_.predicted_n = gen_n_;
      last_.predicted_ms = gen_ms_;
    }
    if (!emit(t)) { fin = Finish::Cancelled; break; }
    if (eog) { fin = Finish::Stop; break; }
    if ((int)hist_.size() + 1 >= max_ctx_) { fin = Finish::Length; break; }
    if ((int)gen.size() >= max_tokens) { fin = Finish::Length; break; }
    if (!decode_started) { td.reset(); decode_started = true; }
    if (need_cpu_logits) {
      m_->decode(t, lg.data());
      decode_steps_done++;
      int32_t evicted_rep_tok = -1;
      if (p.repeat_last_n > 0 && hist_.size() >= (size_t)p.repeat_last_n) {
        evicted_rep_tok = hist_[hist_.size() - (size_t)p.repeat_last_n];
      }
      hist_.push_back(t);
      context_used_.store(hist_.size(), std::memory_order_relaxed);
      sampler_.observe_token(t, evicted_rep_tok);
    } else if (use_spec) {
      drafter_->observe_one(t, true, last_m);
      int32_t in_buf[8], out_buf[8];
      float pred_p[8], out_m[8];
      int tier = 0;
      int k = drafter_->propose(t, in_buf, tier, pred_p);
      k = std::min(k, max_ctx_ - 1 - (int)hist_.size());
      k = std::min(k, max_tokens - (int)gen.size());
      for (int j = 1; j < k; j++) if (tok_.is_eog(in_buf[j])) { k = j; break; }
      Timer tstep;
      if (k <= 1) {
        next_gpu_tok = m_->decode(t);
        decode_steps_done++;
        hist_.push_back(t);
        context_used_.store(hist_.size(), std::memory_order_relaxed);
        last_m = m_->last_margin();
        drafter_->record_step(1, 1, tstep.ms(), 0);
      } else {
        float reach[8];
        reach[0] = 1.0f;
        for (int j = 1; j < k; j++) reach[j] = reach[j - 1] * pred_p[j];
        int keep = m_->verify_step(in_buf, k, out_buf, out_m, reach);
        decode_steps_done++;
        drafter_->record_step(k, keep, tstep.ms(), tier, pred_p);
        spec_steps++;
        drafts_prop += (k - 1);
        drafts_acc += (keep - 1);
        {
          std::lock_guard<std::mutex> g(smu_);
          spec_steps_ = spec_steps;
          drafts_prop_ = drafts_prop;
          drafts_acc_ = drafts_acc;
        }
        for (int j = 0; j < keep; j++) hist_.push_back(in_buf[j]);
        context_used_.store(hist_.size(), std::memory_order_relaxed);
        bool stop_burst = false;
        for (int j = 0; j < keep - 1; j++) {
          int32_t atok = out_buf[j];
          gen.push_back(atok);
          const bool aeog = tok_.is_eog(atok);
          {
            std::lock_guard<std::mutex> g(smu_);
            gen_n_ = (int)gen.size(); gen_ms_ = td.ms();
            last_.predicted_n = gen_n_; last_.predicted_ms = gen_ms_;
          }
          if (!emit(atok)) { fin = Finish::Cancelled; stop_burst = true; break; }
          if (aeog) { fin = Finish::Stop; stop_burst = true; break; }
          if ((int)gen.size() >= max_tokens) { fin = Finish::Length; stop_burst = true; break; }
          drafter_->observe_one(atok, true, out_m[j]);
        }
        if (stop_burst) break;
        next_gpu_tok = out_buf[keep - 1];
        last_m = out_m[keep - 1];
      }
    } else if (gpu_greedy) {
      next_gpu_tok = m_->decode(t);
      decode_steps_done++;
      hist_.push_back(t);
      context_used_.store(hist_.size(), std::memory_order_relaxed);
    } else if (gpu_gumbel) {
      next_gpu_tok = m_->decode(t, nullptr, (float)p.temperature, rng_());
      decode_steps_done++;
      hist_.push_back(t);
      context_used_.store(hist_.size(), std::memory_order_relaxed);
    } else {
      m_->decode_topk(t, gpu_k, (float)p.temperature, tk_out);
      decode_steps_done++;
      next_gpu_tok = sample_from_topk(tk_out);
      hist_.push_back(t);
      context_used_.store(hist_.size(), std::memory_order_relaxed);
    }
  }
  const double dec_ms = decode_steps_done > 0 ? td.ms() : 0.0;
  {
    std::lock_guard<std::mutex> g(smu_);
    gen_ms_ = dec_ms;
    last_.predicted_ms = dec_ms;
    phase_ = vision_inflight_ > 0 ? "vision_encoding" : "idle";
    spec_active_ = false;
  }
  const double dec_tok_s = ds41::compute_decode_tok_s((int)gen.size(), dec_ms);
  if (spec_steps > 0)
    fprintf(stderr, "serve: generated %zu tokens in %.0f ms (%.2f tok/s | spec %d steps, drafts %ld/%ld = %.1f%%)\n",
            gen.size(), dec_ms, dec_tok_s, spec_steps, drafts_acc, drafts_prop,
            drafts_prop ? 100.0 * drafts_acc / drafts_prop : 0.0);
  else
    fprintf(stderr, "serve: generated %zu tokens in %.0f ms (%.2f tok/s)\n", gen.size(), dec_ms, dec_tok_s);
  return fin;
}

std::unique_ptr<server::Backend> make_model_backend(const tok::Tokenizer& t, const std::string& id) {
  return std::make_unique<ModelBackend>(t, id);
}

}  // namespace ms
