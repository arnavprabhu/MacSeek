#include "app/model_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unordered_map>

#include "core/env.hpp"
#include "core/timer.hpp"
#include "store/experts.hpp"
#include "tok/json.hpp"

namespace ms {

using server::Finish;
using server::GenParams;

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
  m_->set_progress([this](int done, int total) {
    std::lock_guard<std::mutex> g(smu_);
    pf_done_ = done; pf_total_ = total;
  });
}

server::GenStats ModelBackend::last_stats() const {
  std::lock_guard<std::mutex> g(smu_);
  return last_;
}

std::string ModelBackend::status_json() const {
  LayerStats cs;
  uint64_t arena_bytes = 0;
  int arena_slots = 0, arena_pinned = 0;
  bool arena_resident = false;
  if (m_) {
    const ExpertCache& ec = m_->experts();
    cs = ec.total_stats();
    arena_bytes = ec.arena_bytes();
    arena_slots = ec.n_slots();
    arena_pinned = ec.n_pinned();
    arena_resident = ec.arena_resident();
  }
  std::lock_guard<std::mutex> g(smu_);
  json::Value r = json::Value::object();
  r.set("model", json::Value(id_));
  r.set("phase", json::Value(phase_));
  r.set("prefill_done", json::Value((long long)pf_done_));
  r.set("prefill_total", json::Value((long long)pf_total_));
  r.set("generated", json::Value((long long)gen_n_));
  r.set("decode_tok_s", json::Value(gen_ms_ > 0 ? gen_n_ / (gen_ms_ / 1e3) : 0.0));
  r.set("context_used", json::Value((long long)hist_.size()));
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
  return r.dump();
}

static bool is_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {   // a is a prefix of b
  return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
}

bool ModelBackend::prepare_images(const std::vector<json::Value>& image_blocks,
                                  const std::vector<int32_t>& raw_ids,
                                  std::vector<int32_t>& expanded_ids,
                                  std::vector<server::ImageAttachment>& out_atts,
                                  std::string* err,
                                  int* http_status) {
  return server::prepare_multimodal_images(m_->vision(), m_->config().dim, image_blocks, raw_ids, expanded_ids,
                                           out_atts, err, http_status);
}

int32_t ModelBackend::sample(std::vector<float>& lg, const GenParams& p, const std::vector<int32_t>& gen) {
  const int V = (int)lg.size();
  for (auto& [id, b] : p.logit_bias) if (id >= 0 && id < V) lg[id] += b;
  if (p.ignore_eos) for (int32_t e : eog_) lg[e] = -INFINITY;
  // repetition penalty (llama.cpp): over the last repeat_last_n tokens of the sequence (prompt + generated)
  if (p.repetition_penalty != 1.0 && p.repeat_last_n != 0) {
    const size_t n = p.repeat_last_n < 0 ? hist_.size() : std::min(hist_.size(), (size_t)p.repeat_last_n);
    std::vector<int32_t> seen(hist_.end() - n, hist_.end());
    std::sort(seen.begin(), seen.end());
    seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
    for (int32_t id : seen)
      if (id >= 0 && id < V) lg[id] = lg[id] > 0 ? lg[id] / (float)p.repetition_penalty : lg[id] * (float)p.repetition_penalty;
  }
  // presence / frequency penalties (OpenAI): over the tokens generated in this request
  if (p.presence_penalty != 0.0 || p.frequency_penalty != 0.0) {
    std::unordered_map<int32_t, int> cnt;
    for (int32_t id : gen) cnt[id]++;
    for (auto& [id, c] : cnt)
      if (id >= 0 && id < V) lg[id] -= (float)(p.frequency_penalty * c + p.presence_penalty);
  }
  int best = 0;
  for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
  if (p.temperature <= 0.0 || p.top_k == 1) return best;
  const float inv_t = 1.0f / (float)p.temperature;
  const float mx = lg[best];
  // candidates: top_k if set, else the top 4096 by logit (enough for any practical top_p / min_p); the full
  // vocabulary only when no truncation is requested
  const bool truncate = p.top_k > 0 || p.top_p < 1.0 || p.min_p > 0.0;
  cand_.clear();
  if (!truncate) {
    probs_.resize(V);
    double z = 0;
    for (int i = 0; i < V; i++) { probs_[i] = std::exp((lg[i] - mx) * inv_t); z += probs_[i]; }
    double r = std::uniform_real_distribution<double>(0, z)(rng_), acc = 0;
    for (int i = 0; i < V; i++) { acc += probs_[i]; if (acc >= r) return i; }
    return best;
  }
  int K = p.top_k > 0 ? std::min(p.top_k, V) : std::min(4096, V);
  cand_.reserve(V);
  for (int i = 0; i < V; i++) if (std::isfinite(lg[i])) cand_.push_back({lg[i], i});
  K = std::min<int>(K, (int)cand_.size());
  if (K <= 0) return best;
  std::partial_sort(cand_.begin(), cand_.begin() + K, cand_.end(), [](auto& a, auto& b) { return a.first > b.first; });
  cand_.resize(K);
  std::vector<double> pr(K);
  double z = 0;
  for (int i = 0; i < K; i++) { pr[i] = std::exp((cand_[i].first - mx) * inv_t); z += pr[i]; }
  for (auto& x : pr) x /= z;
  int keep = K;
  if (p.min_p > 0.0) {
    const double th = p.min_p * pr[0];
    for (int i = 1; i < keep; i++) if (pr[i] < th) { keep = i; break; }
  }
  if (p.top_p < 1.0) {
    double acc = 0;
    for (int i = 0; i < keep; i++) { acc += pr[i]; if (acc >= p.top_p) { keep = i + 1; break; } }
  }
  double tot = 0;
  for (int i = 0; i < keep; i++) tot += pr[i];
  double r = std::uniform_real_distribution<double>(0, tot)(rng_), acc = 0;
  for (int i = 0; i < keep; i++) { acc += pr[i]; if (acc >= r) return cand_[i].second; }
  return cand_[0].second;
}

Finish ModelBackend::generate(const std::vector<int32_t>& prompt, const GenParams& p,
                              const std::function<bool(int32_t)>& emit) {
  {
    std::lock_guard<std::mutex> g(smu_);
    requests_++; phase_ = "prefill"; pf_done_ = 0; pf_total_ = 0; gen_n_ = 0; gen_ms_ = 0;
    spec_active_ = false; spec_steps_ = 0; drafts_acc_ = 0; drafts_prop_ = 0;
    last_ = server::GenStats{};
    last_.prompt_n = (int)prompt.size();
  }
  auto set_phase = [&](const char* ph) { std::lock_guard<std::mutex> g(smu_); phase_ = ph; };
  if (prompt.empty()) { set_phase("idle"); return Finish::Error; }
  if ((int)prompt.size() >= max_ctx_) {
    fprintf(stderr, "serve: prompt of %zu tokens exceeds the context (%d)\n", prompt.size(), max_ctx_);
    set_phase("idle");
    return Finish::Error;
  }
  if (p.has_seed) rng_.seed(p.seed);
  auto prefix_imgs_match = [&](size_t plen, const std::vector<ImgMeta>& prev) -> bool {
    for (const auto& cur : p.images) {
      if ((size_t)cur.start < plen && plen < (size_t)(cur.start + cur.n_tokens)) return false;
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
      if ((size_t)(cur.start + cur.n_tokens) <= limit)
        out.push_back(ImgMeta{cur.start, cur.n_tokens, cur.hash_lo, cur.hash_hi});
    }
    return out;
  };
  auto slice_vl = [&](int seg_off, int seg_len, std::vector<ds41::VlSpan>& sp) -> bool {
    std::string vl_err;
    if (!server::slice_image_attachments(p.images, seg_off, seg_len, m_->config().dim, sp, &vl_err)) {
      fprintf(stderr, "serve: %s\n", vl_err.c_str());
      return false;
    }
    return true;
  };

  // reuse the longest cached prefix: the live state (previous prompt + reply) or the snapshot taken right after the
  // previous prompt's prefill (chat templates drop earlier reasoning, so the live state often diverges)
  size_t live = (is_prefix(hist_, prompt) && hist_.size() < prompt.size() && prefix_imgs_match(hist_.size(), hist_imgs_))
                    ? hist_.size()
                    : 0;
  size_t sn = (snap_ && is_prefix(snap_toks_, prompt) && snap_toks_.size() < prompt.size() &&
               prefix_imgs_match(snap_toks_.size(), snap_imgs_))
                  ? snap_toks_.size()
                  : 0;
  size_t cached = 0;
  if (live > 0 && live >= sn) {
    cached = live;
  } else if (sn > 0 && m_->restore(*snap_)) {
    hist_ = snap_toks_;
    hist_imgs_ = snap_imgs_;
    cached = sn;
  } else {
    m_->reset();
    hist_.clear();
    hist_imgs_.clear();
  }
  const int V = m_->config().vocab;
  const bool need_cpu_logits = !p.logit_bias.empty() || p.ignore_eos ||
                               (p.repetition_penalty != 1.0 && p.repeat_last_n != 0) ||
                               p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 ||
                               (p.top_k > 64);
  const bool gpu_greedy = !need_cpu_logits && (p.temperature <= 0.0 || p.top_k == 1);
  const bool gpu_gumbel = !need_cpu_logits && !gpu_greedy && p.top_k <= 0 && p.top_p >= 1.0 && p.min_p <= 0.0;
  const bool gpu_topk = !need_cpu_logits && !gpu_greedy && !gpu_gumbel;

  auto sample_from_topk = [&](const ds41::TopKOut& tk) -> int32_t {
    const int K = tk.k;
    if (K <= 1 || p.temperature <= 0.0) return (int32_t)tk.ids[0];
    const double inv_t = 1.0 / p.temperature;
    double pr[64];
    for (int i = 0; i < K; i++) pr[i] = std::exp((double)tk.vals[i] * inv_t - (double)tk.lse);
    int keep = K;
    if (p.min_p > 0.0) {
      const double th = p.min_p * pr[0];
      for (int i = 1; i < keep; i++) if (pr[i] < th) { keep = i; break; }
    }
    if (p.top_p < 1.0) {
      double acc = 0.0;
      for (int i = 0; i < keep; i++) { acc += pr[i]; if (acc >= p.top_p) { keep = i + 1; break; } }
    }
    double tot = 0.0;
    for (int i = 0; i < keep; i++) tot += pr[i];
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng_), acc = 0.0;
    for (int i = 0; i < keep; i++) { acc += pr[i]; if (acc >= r) return (int32_t)tk.ids[i]; }
    return (int32_t)tk.ids[keep - 1];
  };

  std::vector<float> lg;
  if (need_cpu_logits) lg.resize(V);
  ds41::TopKOut tk_out;
  int32_t first_tok = -1;
  const int gpu_k = p.top_k > 0 ? std::min(p.top_k, 64) : 64;
  auto run_tail_prefill = [&](int seg_off, int len) -> bool {
    const int32_t* ptr = prompt.data() + seg_off;
    std::vector<ds41::VlSpan> vsp;
    if (!slice_vl(seg_off, len, vsp)) return false;
    const ds41::VlSpan* vp = vsp.empty() ? nullptr : vsp.data();
    const int vn = (int)vsp.size();
    if (need_cpu_logits) {
      m_->prefill(ptr, len, nullptr, lg.data(), vp, vn);
    } else if (gpu_topk) {
      m_->prefill_topk(ptr, len, gpu_k, (float)p.temperature, tk_out, vp, vn);
      first_tok = sample_from_topk(tk_out);
    } else if (gpu_gumbel) {
      // Prefill runs greedy on the final step; sample temperature-only via topk(64) or greedy if T<=0.
      m_->prefill_topk(ptr, len, 64, (float)p.temperature, tk_out, vp, vn);
      first_tok = sample_from_topk(tk_out);
    } else {
      first_tok = m_->prefill(ptr, len, nullptr, nullptr, vp, vn);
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
    if (!slice_vl((int)cached, (int)(cut - cached), vsp)) { set_phase("idle"); return Finish::Error; }
    m_->prefill(prompt.data() + cached, (int)(cut - cached), nullptr, nullptr,
                vsp.empty() ? nullptr : vsp.data(), (int)vsp.size());
    snap_ = m_->snapshot();
    snap_toks_.assign(prompt.begin(), prompt.begin() + cut);
    snap_imgs_ = to_img_meta(cut);
    if (!run_tail_prefill((int)cut, (int)(prompt.size() - cut))) { set_phase("idle"); return Finish::Error; }
  } else {
    if (!run_tail_prefill((int)cached, (int)(prompt.size() - cached))) { set_phase("idle"); return Finish::Error; }
    if (cut == 0) { snap_ = m_->snapshot(); snap_toks_ = prompt; snap_imgs_ = to_img_meta(prompt.size()); }
  }
  const double pf_ms = tp.ms();
  hist_ = prompt;
  hist_imgs_ = to_img_meta(prompt.size());
  {
    std::lock_guard<std::mutex> g(smu_);
    last_.cached_n = (int)cached;
    last_.prompt_ms = pf_ms;
    phase_ = "decode";
  }
  fprintf(stderr, "serve: prompt %zu tokens (%zu cached) prefill %.0f ms\n", prompt.size(), cached, pf_ms);
  std::vector<int32_t> gen;
  Timer td;
  Finish fin = Finish::Length;
  int32_t next_gpu_tok = first_tok;
  const bool use_spec = gpu_greedy && spec_k_ >= 2 && (bool)drafter_;
  if (use_spec) {
    drafter_->reset();
    if (!prompt.empty()) drafter_->observe(prompt.data(), (int)prompt.size(), false);
    drafter_->mark_prompt_end();
  }
  {
    std::lock_guard<std::mutex> g(smu_);
    spec_active_ = use_spec;
  }
  float last_m = -1.f;
  int spec_steps = 0;
  long drafts_acc = 0, drafts_prop = 0;
  while (p.max_tokens < 0 || (int)gen.size() < p.max_tokens) {
    int32_t t = need_cpu_logits ? sample(lg, p, gen) : next_gpu_tok;
    gen.push_back(t);
    const bool eog = tok_.is_eog(t);
    {
      std::lock_guard<std::mutex> g(smu_);
      gen_n_ = (int)gen.size(); gen_ms_ = td.ms();
      last_.predicted_n = gen_n_; last_.predicted_ms = gen_ms_;
    }
    if (!emit(t)) { fin = Finish::Cancelled; break; }
    if (eog) { fin = Finish::Stop; break; }
    if ((int)hist_.size() + 1 >= max_ctx_) { fin = Finish::Length; break; }
    if (p.max_tokens >= 0 && (int)gen.size() >= p.max_tokens) { fin = Finish::Length; break; }
    if (need_cpu_logits) {
      m_->decode(t, lg.data());
      hist_.push_back(t);
    } else if (use_spec) {
      drafter_->observe_one(t, true, last_m);
      int32_t in_buf[8], out_buf[8];
      float pred_p[8], out_m[8];
      int tier = 0;
      int k = drafter_->propose(t, in_buf, tier, pred_p);
      k = std::min(k, max_ctx_ - 1 - (int)hist_.size());
      if (p.max_tokens >= 0) k = std::min(k, p.max_tokens - (int)gen.size());
      for (int j = 1; j < k; j++) if (tok_.is_eog(in_buf[j])) { k = j; break; }
      Timer tstep;
      if (k <= 1) {
        next_gpu_tok = m_->decode(t);
        hist_.push_back(t);
        last_m = m_->last_margin();
        drafter_->record_step(1, 1, tstep.ms(), 0);
      } else {
        float reach[8];
        reach[0] = 1.0f;
        for (int j = 1; j < k; j++) reach[j] = reach[j - 1] * pred_p[j];
        int keep = m_->verify_step(in_buf, k, out_buf, out_m, reach);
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
          if (p.max_tokens >= 0 && (int)gen.size() >= p.max_tokens) { fin = Finish::Length; stop_burst = true; break; }
          drafter_->observe_one(atok, true, out_m[j]);
        }
        if (stop_burst) break;
        next_gpu_tok = out_buf[keep - 1];
        last_m = out_m[keep - 1];
      }
    } else if (gpu_greedy) {
      next_gpu_tok = m_->decode(t);
      hist_.push_back(t);
    } else if (gpu_gumbel) {
      next_gpu_tok = m_->decode(t, nullptr, (float)p.temperature, rng_());
      hist_.push_back(t);
    } else {
      m_->decode_topk(t, gpu_k, (float)p.temperature, tk_out);
      next_gpu_tok = sample_from_topk(tk_out);
      hist_.push_back(t);
    }
  }
  {
    std::lock_guard<std::mutex> g(smu_);
    last_.predicted_ms = td.ms();
    phase_ = "idle";
    spec_active_ = false;
  }
  if (spec_steps > 0)
    fprintf(stderr, "serve: generated %zu tokens in %.0f ms (%.2f tok/s | spec %d steps, drafts %ld/%ld = %.1f%%)\n",
            gen.size(), td.ms(), gen.size() / (td.ms() / 1e3), spec_steps, drafts_acc, drafts_prop,
            drafts_prop ? 100.0 * drafts_acc / drafts_prop : 0.0);
  else
    fprintf(stderr, "serve: generated %zu tokens in %.0f ms (%.2f tok/s)\n", gen.size(), td.ms(), gen.size() / (td.ms() / 1e3));
  return fin;
}

std::unique_ptr<server::Backend> make_model_backend(const tok::Tokenizer& t, const std::string& id) {
  return std::make_unique<ModelBackend>(t, id);
}

}  // namespace ms
