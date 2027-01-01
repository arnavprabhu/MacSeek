#pragma once
// Deterministic 6-tier PPM + occurrence-chained + resync-cursor + tokenizer-aware byte/indent speculative drafter
// (0 external weights, < 15 us/step, 100% bit-exact when verified by Model::verify_step).
//   Tier 1 (S4+): Occurrence-chained exact token suffix matcher (lengths 4..16, consensus voting).
//   Tier 2 (S3+): Consensus / online length-3 exact token suffix matcher.
//   Tier 3 (Tri): Top-4 count/recency + smooth logit-margin-tagged trigram table (262K buckets).
//   Tier 4 (Bi):  High-confidence forced bigram table (65K buckets).
//   Tier 5 (Rs):  Near-copy 2-token Resync Cursor (re-locks after single-value divergences in JSON/code).
//   Tier 6 (By):  Tokenizer-aware byte-level + indentation-translating suffix matcher (catches Python/JSON indent
//                 shifts, leading-space / case variants, and subword BPE boundary splits!).
//   Cost DP: Live online split hit/miss cost-model DP maximizing E[tokens] / E[cost(K)] with per-tier calibration.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "core/env.hpp"
#include "tok/tokenizer.hpp"

namespace ms::ds41 {

class SpecDrafter {
 public:
  struct Options {
    int max_k = 8;           // max total tokens per verify_step (1 known + up to max_k-1 drafts), <= 8
    int min_suffix = 3;      // minimum suffix match length for Tier 1/2
    bool use_trigram = true; // enable Tier 3 trigram fallback
    bool use_bigram = true;  // enable Tier 4 bigram fallback
    bool use_resync = true;  // enable Tier 5 near-copy resync cursor
    bool use_byte = true;    // enable Tier 6 tokenizer-aware byte/indent suffix matcher
    bool use_rare = true;    // enable Tier 7 IDF rare-token + subword identifier completion
    bool use_indent = true;  // enable Tier 8 structural line-indentation carry-over
    bool adaptive = true;    // enable live cost-model DP & per-tier calibration
    int norm_curve = -1;     // -1 = MACSEEK_SPEC_NORM_CURVE env (default 1), 0 = legacy fixed ms, 1 = ratio scaling
    int warmup_steps = -1;   // -1 = MACSEEK_SPEC_WARMUP_STEPS env (default 4), 0 = legacy immediate EMA lock
    int extrap_cost = -1;    // -1 = MACSEEK_SPEC_EXTRAP_COST env (default 0, opt-in), 0 = legacy priors & binary reach, 1 = extrapolated costs & continuous acceptance
    size_t max_undo_tokens = 8192; // cap post-checkpoint undo log growth; disables rollback if exceeded
    bool raw_prob_cal = (ms::env_int("MACSEEK_SPEC_RAW_CAL", 1) != 0);  // accumulate raw_p in tier calibration
    bool reset_tier_on_sync = (ms::env_int("MACSEEK_SPEC_RESET_TIER_ON_SYNC", 1) != 0);  // reset tier priors on sync_prompt
    bool split_t1_cal = (ms::env_int("MACSEEK_SPEC_T1_SPLIT_CAL", 0) != 0);  // opt-in split Tier 1 cal by L==4 vs L>=5 & entry vs tail
    bool true_obs_gates = (ms::env_int("MACSEEK_SPEC_TRUE_OBS_GATES", 0) != 0);  // opt-in: gate Tier 3/4/7 on true obs counts
  };

  enum class SyncMode { Incremental, RolledBack, FullReset };

  SpecDrafter() : SpecDrafter(Options{}, nullptr) {}
  explicit SpecDrafter(Options o, const tok::Tokenizer* tok = nullptr) : o_(o), tok_(tok) {
    if (o_.max_k > 8) o_.max_k = 8;
    if (o_.max_k < 2) o_.max_k = 2;
    head3_.assign(kSufSize, -1);
    tri_.assign(kTriSize, Top4Entry{});
    bi_.assign(kBiSize, Top4Entry{});
    ident_.assign(kIdentSize, Top4Entry{});
    uni_cnt_.assign(kUniSize, 0);
    if (tok_ && o_.use_byte) head_b6_.assign(kByteSize, -1);
    reset_stats();
  }

  void set_tokenizer(const tok::Tokenizer* tok) {
    tok_ = tok;
    if (tok_ && o_.use_byte && head_b6_.empty()) head_b6_.assign(kByteSize, -1);
  }

  void reset_cursor() {
    cursor_pos_ = -1;
    cursor_stale_ = 0;
    last_prop_pos_ = -1;
    c2_cand_ = -1;
    for (int i = 0; i < 8; i++) {
      last_tier_of_[i] = 0;
      last_raw_p_[i] = 0.0f;
      last_t1_bucket_[i] = -1;
      last_t1_is_tail_[i] = 0;
    }
  }

  void clear_checkpoint() {
    ckpt_valid_ = false;
    ckpt_overflowed_ = false;
    ckpt_len_ = 0;
    ckpt_byte_len_ = 0;
    undo_top4_.clear();
    undo_uni_inc_.clear();
  }

  void set_checkpoint() {
    ckpt_len_ = hist_.size();
    ckpt_byte_len_ = bytes_.size();
    ckpt_indent_ = IndentState{at_line_start_, prev_was_opener_, prev_was_dedent_, line_has_code_,
                               cur_indent_, last_non_ws_, last_indent_tok_, last_open_indent_tok_};
    undo_top4_.clear();
    undo_uni_inc_.clear();
    ckpt_valid_ = true;
    ckpt_overflowed_ = false;
  }

  bool has_checkpoint() const { return ckpt_valid_; }
  size_t checkpoint_len() const { return ckpt_len_; }
  bool checkpoint_overflowed() const { return ckpt_overflowed_; }

  size_t hist_size() const { return hist_.size(); }
  const std::vector<int32_t>& history() const { return hist_; }

  size_t common_prefix_len(const int32_t* toks, size_t n) const {
    const size_t lim = std::min(hist_.size(), n);
    size_t i = 0;
    while (i < lim && hist_[i] == toks[i]) i++;
    return i;
  }

  bool rollback_to(size_t target_len) {
    if (target_len == hist_.size()) {
      reset_cursor();
      return true;
    }
    if (!ckpt_valid_ || target_len != ckpt_len_ || target_len > hist_.size()) return false;
    for (size_t pos = hist_.size(); pos-- > target_len; ) {
      if (pos >= 3) {
        const size_t s = pos - 3;
        const size_t idx = (size_t)hash3(hist_[s], hist_[s + 1], hist_[s + 2]) & (kSufSize - 1);
        head3_[idx] = prev_occ_[s];
        prev_occ_[s] = -1;
      }
      const size_t ui = (size_t)(uint32_t)hist_[pos] & (kUniSize - 1);
      if (undo_uni_inc_[pos - target_len]) uni_cnt_[ui]--;
    }
    if (!head_b6_.empty() && bytes_.size() > ckpt_byte_len_) {
      if (bytes_.size() >= 6) {
        const size_t first_new_i = (ckpt_byte_len_ >= 6) ? (ckpt_byte_len_ - 5) : 0;
        const size_t last_new_i = bytes_.size() - 6;
        for (size_t i = last_new_i + 1; i-- > first_new_i; ) {
          const size_t idx = (size_t)hash6_ci(bytes_.data() + i) & (kByteSize - 1);
          head_b6_[idx] = prev_b6_[i];
          prev_b6_[i] = -1;
        }
      }
      bytes_.resize(ckpt_byte_len_);
      prev_b6_.resize(ckpt_byte_len_);
    }
    for (size_t i = undo_top4_.size(); i-- > 0; ) {
      const Top4Undo& u = undo_top4_[i];
      if (u.table == TableId::Bi) bi_[u.idx] = u.prev;
      else if (u.table == TableId::Tri) tri_[u.idx] = u.prev;
      else ident_[u.idx] = u.prev;
    }
    hist_.resize(target_len);
    prev_occ_.resize(target_len);
    at_line_start_ = ckpt_indent_.at_line_start;
    prev_was_opener_ = ckpt_indent_.prev_was_opener;
    prev_was_dedent_ = ckpt_indent_.prev_was_dedent;
    line_has_code_ = ckpt_indent_.line_has_code;
    cur_indent_ = ckpt_indent_.cur_indent;
    last_non_ws_ = ckpt_indent_.last_non_ws;
    last_indent_tok_ = ckpt_indent_.last_indent_tok;
    last_open_indent_tok_ = ckpt_indent_.last_open_indent_tok;
    undo_top4_.clear();
    undo_uni_inc_.clear();
    reset_cursor();
    return true;
  }

  // Synchronize drafter state to `toks[0..n)` using prefix reuse or checkpoint rollback when possible,
  // placing the new checkpoint at `ckpt_pos`, resetting per-request cursor fields, and marking prompt end.
  SyncMode sync_prompt(const int32_t* toks, size_t n, size_t ckpt_pos) {
    if (ckpt_pos > n) ckpt_pos = n;
    const size_t lcp = common_prefix_len(toks, n);
    SyncMode mode = SyncMode::FullReset;
    if (lcp == hist_.size()) {
      mode = SyncMode::Incremental;
    } else if (ckpt_valid_ && lcp >= ckpt_len_ && rollback_to(ckpt_len_)) {
      mode = SyncMode::RolledBack;
    } else {
      reset();
      mode = SyncMode::FullReset;
    }
    const size_t cur = hist_.size();
    if (ckpt_pos >= cur) {
      if (!ckpt_valid_ || ckpt_len_ != ckpt_pos) {
        clear_checkpoint();
        if (ckpt_pos > cur) observe(toks + cur, (int)(ckpt_pos - cur), false);
        set_checkpoint();
      }
      if (n > ckpt_pos) observe(toks + ckpt_pos, (int)(n - ckpt_pos), false);
    } else {
      if (!ckpt_valid_ || ckpt_len_ != ckpt_pos) clear_checkpoint();
      if (n > cur) observe(toks + cur, (int)(n - cur), false);
    }
    reset_cursor();
    if (o_.reset_tier_on_sync && mode != SyncMode::FullReset) {
      reset_tier_calibration();
    }
    mark_prompt_end();
    return mode;
  }

  void reset() {
    hist_.clear();
    prev_occ_.clear();
    bytes_.clear();
    prev_b6_.clear();
    prompt_end_ = 0;
    prompt_byte_end_ = 0;
    reset_cursor();
    clear_checkpoint();
    std::fill(head3_.begin(), head3_.end(), -1);
    if (!head_b6_.empty()) std::fill(head_b6_.begin(), head_b6_.end(), -1);
    std::fill(tri_.begin(), tri_.end(), Top4Entry{});
    std::fill(bi_.begin(), bi_.end(), Top4Entry{});
    std::fill(ident_.begin(), ident_.end(), Top4Entry{});
    std::fill(uni_cnt_.begin(), uni_cnt_.end(), 0);
    at_line_start_ = false;
    prev_was_opener_ = false;
    prev_was_dedent_ = false;
    line_has_code_ = false;
    cur_indent_ = 0;
    last_non_ws_ = 0;
    last_indent_tok_ = -1;
    last_open_indent_tok_ = -1;
    reset_stats();
  }

  void reset_tier_calibration() {
    // Per-tier calibration priors: 0=none, 1=S4+, 2=S3+, 3=Tri, 4=Bi, 5=Rs, 6=Byte, 7=Rare/Ident, 8=Indent
    const float p_sum[kNumTiers] = {6.f, 6.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f, 5.f};
    const float h_sum[kNumTiers] = {6.f, 6.f, 4.0f, 4.2f, 2.8f, 3.8f, 3.6f, 4.0f, 3.8f};
    for (int i = 0; i < kNumTiers; i++) {
      tier_props_[i] = tier_hits_[i] = 0;
      tier_pred_sum_[i] = p_sum[i];
      tier_hit_sum_[i] = h_sum[i];
    }
    // Split Tier 1 (S4+) priors: bucket 0 = L==4, bucket 1 = L>=5; separate entry (j==1) and conditional tail (j>=2).
    for (int b = 0; b < 2; b++) {
      t1_entry_pred_sum_[b] = 6.f;
      t1_entry_hit_sum_[b] = 6.f;
      t1_tail_obs_sum_[b] = 5.f;
      t1_tail_hit_sum_[b] = (b == 1) ? 4.4f : 4.0f;
    }
  }

  void reset_stats() {
    norm_curve_ = (o_.norm_curve >= 0) ? (o_.norm_curve != 0) : (ms::env_int("MACSEEK_SPEC_NORM_CURVE", 1) != 0);
    warmup_steps_ = (o_.warmup_steps >= 0) ? o_.warmup_steps : (int)std::max<long>(0, ms::env_int("MACSEEK_SPEC_WARMUP_STEPS", 4));
    extrap_cost_ = (o_.extrap_cost >= 0) ? (o_.extrap_cost != 0) : (ms::env_int("MACSEEK_SPEC_EXTRAP_COST", 0) != 0);
    for (int k = 0; k < 9; k++) { cost_hit_[k] = kLegacyHits[k]; cost_miss_[k] = kLegacyMiss[k]; k_seen_[k] = 0; }
    ref_k1_ms_ = kBaseK1Ms;
    reset_tier_calibration();
    c2_cand_ = -1; c2_checks_ = 0; c2_hits_ = 0;
  }

  void mark_prompt_end() {
    prompt_end_ = (int)hist_.size();
    prompt_byte_end_ = (int)bytes_.size();
  }

  void observe(const int32_t* toks, int n, bool online = false) {
    hist_.reserve(hist_.size() + (size_t)n);
    prev_occ_.reserve(prev_occ_.size() + (size_t)n);
    if (tok_ && o_.use_byte) {
      bytes_.reserve(bytes_.size() + (size_t)n * 5);
      prev_b6_.reserve(prev_b6_.size() + (size_t)n * 5);
    }
    for (int i = 0; i < n; i++) observe_one(toks[i], online, -1.f);
  }

  // margin >= 0: top1 - second-chunk-max logit margin from model output.
  // Smooth confidence tagging: forced (>= 1.6f), neutral [0.9..1.6), ambiguous (< 0.9f).
  void observe_one(int32_t tok, bool online = true, float margin = -1.f) {
    if (ckpt_valid_ && (hist_.size() - ckpt_len_) >= o_.max_undo_tokens) {
      ckpt_valid_ = false;
      ckpt_overflowed_ = true;
      undo_top4_.clear();
      undo_uni_inc_.clear();
    }
    const int pos = (int)hist_.size();
    hist_.push_back(tok);
    prev_occ_.push_back(-1);
    const size_t ui = (size_t)(uint32_t)tok & (kUniSize - 1);
    const bool uni_inc = (uni_cnt_[ui] < 65000u);
    if (uni_inc) uni_cnt_[ui]++;
    if (ckpt_valid_) undo_uni_inc_.push_back(uni_inc ? 1u : 0u);
    const bool forced = (margin >= 1.6f);
    const bool ambig = (margin >= 0.f && margin < 0.9f);
    const uint16_t w = online ? (forced ? 4u : ambig ? 1u : 2u) : 1u;
    const uint16_t fw = forced ? w : 0u;
    const uint16_t aw = ambig ? w : 0u;
    if (pos >= 1) {
      const uint64_t bkey = (uint64_t)(uint32_t)hist_[pos - 1] + 1ull;
      const size_t bidx = (size_t)mix64(bkey) & (kBiSize - 1);
      if (ckpt_valid_) undo_top4_.push_back(Top4Undo{bi_[bidx], (uint32_t)bidx, TableId::Bi});
      update_top4(bi_[bidx], bkey, tok, w, fw, aw);
    }
    if (pos >= 2) {
      const uint64_t tkey = ((uint64_t)(uint32_t)hist_[pos - 2] << 32) | (uint32_t)hist_[pos - 1];
      const size_t tidx = (size_t)mix64(tkey) & (kTriSize - 1);
      if (ckpt_valid_) undo_top4_.push_back(Top4Undo{tri_[tidx], (uint32_t)tidx, TableId::Tri});
      update_top4(tri_[tidx], tkey ^ 0x9e3779b97f4a7c15ull, tok, w, fw, aw);
    }
    if (pos >= 3) {
      const int s = pos - 3;
      const size_t idx = (size_t)hash3(hist_[s], hist_[s + 1], hist_[s + 2]) & (kSufSize - 1);
      prev_occ_[s] = head3_[idx];
      head3_[idx] = s;
    }
    // Append token piece bytes, index 6-byte windows, update mid-word identifier map & line-indentation tracker.
    if (tok_) {
      std::string_view pc = tok_->piece(tok, false);
      if (!pc.empty()) {
        if (pos >= 1 && o_.use_rare) {
          std::string_view prev_pc = tok_->piece(hist_[pos - 1], false);
          if (is_ident_head(prev_pc)) {
            const uint64_t ikey = (uint64_t)(uint32_t)hist_[pos - 1] + 0x517cc1b727220a95ull;
            const size_t iidx = (size_t)mix64(ikey) & (kIdentSize - 1);
            const int32_t val = is_ident_cont(pc) ? tok : -2;  // -2 = word ended sentinel -> true P(cont | head)!
            if (ckpt_valid_) undo_top4_.push_back(Top4Undo{ident_[iidx], (uint32_t)iidx, TableId::Ident});
            update_top4(ident_[iidx], ikey, val, w, fw, aw);
          }
        }
        if (o_.use_indent) {
          if (at_line_start_ && cur_indent_ == 0) {
            if (is_pure_spaces(pc)) {
              if (prev_was_opener_) last_open_indent_tok_ = tok;
              last_indent_tok_ = tok;
            } else if (pc[0] != '\n' && pc[0] != ' ') {
              last_indent_tok_ = -1;
            }
          }
          if (!line_has_code_ && !is_pure_spaces(pc) && pc[0] != '\n') {
            line_has_code_ = true;
            prev_was_dedent_ = (pc == "return" || pc == "break" || pc == "continue" ||
                                pc == "pass" || pc == "raise" || pc == " return" || pc == " break");
          }
          for (char c : pc) {
            if (c == '\n') {
              prev_was_opener_ = (last_non_ws_ == ':' || last_non_ws_ == '{' ||
                                  last_non_ws_ == '[' || last_non_ws_ == '(');
              cur_indent_ = 0;
              at_line_start_ = true;
              line_has_code_ = false;
            } else if (c == ' ' && at_line_start_) {
              cur_indent_++;
            } else if (c != '\t' && c != '\r') {
              at_line_start_ = false;
              if (c != ' ') last_non_ws_ = c;
            }
          }
        }
        if (o_.use_byte && !head_b6_.empty()) {
          const size_t old_sz = bytes_.size();
          bytes_.append(pc.data(), pc.size());
          prev_b6_.resize(bytes_.size(), -1);
          const size_t start_i = old_sz >= 6 ? (old_sz - 5) : 0;
          const size_t end_i = bytes_.size() >= 6 ? (bytes_.size() - 6) : 0;
          if (bytes_.size() >= 6) {
            for (size_t i = start_i; i <= end_i; i++) {
              const size_t idx = (size_t)hash6_ci(bytes_.data() + i) & (kByteSize - 1);
              prev_b6_[i] = head_b6_[idx];
              head_b6_[idx] = (int)i;
            }
          }
        }
      }
    }
  }

  // Propose [cur_tok, draft_1, ..., draft_{k-1}] and return k in [1..max_k].
  // tier_used: 0=none, 1=S4+, 2=S3+, 3=Tri, 4=Bi, 5=Resync, 6=Byte/Indent.
  int propose(int32_t cur_tok, int32_t* out_toks, int& tier_used, float* out_p = nullptr) const {
    out_toks[0] = cur_tok;
    if (out_p) out_p[0] = 1.0f;
    tier_used = 0;
    last_prop_pos_ = -1;
    c2_cand_ = -1;
    for (int i = 0; i < 8; i++) {
      last_raw_p_[i] = 0.0f;
      last_t1_bucket_[i] = -1;
      last_t1_is_tail_[i] = 0;
    }
    const int N = (int)hist_.size();
    if (N < 2) return 1;
    const bool has_cur = (hist_.back() == cur_tok);
    const int end_p = has_cur ? N : N + 1;
    auto at = [&](int idx) -> int32_t { return idx < N ? hist_[idx] : cur_tok; };

    int32_t cand[8];
    float cp[8];
    float raw_p[8];
    int tier_of[8] = {};
    int8_t t1_bucket_of[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    uint8_t t1_is_tail_of[8] = {};
    cand[0] = cur_tok;
    cp[0] = 1.0f;
    raw_p[0] = 1.0f;
    int max_len = 1;

    // 1) Occurrence-chained exact token suffix match on the last 3..16 tokens!
    int best_pos = -1, best_L = 0, best_walked = 0;
    float best_p1 = 0.f, best_share = 0.f;
    if (end_p >= 4 && o_.min_suffix <= 3) {
      const int32_t a0 = at(end_p - 3), a1 = at(end_p - 2), a2 = at(end_p - 1);
      const size_t idx = (size_t)hash3(a0, a1, a2) & (kSufSize - 1);
      int cur = head3_[idx];
      int32_t vote_tok[12];
      float vote_w[12];
      int vote_pos[12], vote_L[12];
      int n_votes = 0;
      float tot_w = 0.f;
      int walked = 0;
      while (cur >= 0 && walked < 12) {
        if (cur != end_p - 3 && cur + 3 < N &&
            hist_[cur] == a0 && hist_[cur + 1] == a1 && hist_[cur + 2] == a2) {
          walked++;
          int L = 3;
          while (L < 16 && cur - (L - 3) - 1 >= 0 && end_p - L - 1 >= 0 &&
                 hist_[cur - (L - 3) - 1] == at(end_p - L - 1)) {
            L++;
          }
          const int32_t nxt = hist_[cur + 3];
          const float age = (float)(end_p - (cur + 3));
          const float online_mul = (cur >= prompt_end_) ? 2.5f : 1.0f;
          const float wt = (float)(L * L) * online_mul / (1.0f + 0.00015f * age);
          tot_w += wt;
          int found = -1;
          for (int v = 0; v < n_votes; v++) if (vote_tok[v] == nxt) { found = v; break; }
          if (found < 0) {
            vote_tok[n_votes] = nxt;
            vote_w[n_votes] = wt;
            vote_pos[n_votes] = cur + 3;
            vote_L[n_votes] = L;
            n_votes++;
          } else {
            vote_w[found] += wt;
            if (L > vote_L[found]) { vote_L[found] = L; vote_pos[found] = cur + 3; }
          }
        }
        cur = prev_occ_[cur];
      }
      if (n_votes > 0) {
        int bi = 0, b2 = -1;
        for (int v = 1; v < n_votes; v++) if (vote_w[v] > vote_w[bi]) bi = v;
        for (int v = 0; v < n_votes; v++) if (v != bi && (b2 < 0 || vote_w[v] > vote_w[b2])) b2 = v;
        if (b2 >= 0) c2_cand_ = vote_tok[b2];
        best_pos = vote_pos[bi];
        best_L = vote_L[bi];
        best_walked = walked;
        best_share = vote_w[bi] / std::max(tot_w, 1e-6f);
        const bool strong_s3 = (best_L == 3) &&
                               ((walked >= 2 && best_share >= 0.78f) || (best_pos >= prompt_end_ && best_share >= 0.90f));
        const float len_prior = best_L >= 8 ? 0.98f : best_L >= 6 ? 0.95f : best_L >= 5 ? 0.87f :
                                best_L >= 4 ? (walked >= 2 && best_share >= 0.78f ? 0.80f : 0.66f) :
                                (strong_s3 ? 0.66f : 0.30f);
        const float cons_boost = (walked >= 2 && best_share > 0.75f && best_L >= 5) ? 0.05f : 0.0f;
        best_p1 = std::min(0.98f, len_prior * (0.45f + 0.55f * best_share) + cons_boost);
      }
    }

    if (best_pos >= 0 && best_L >= o_.min_suffix && best_p1 >= 0.44f) {
      const int t1 = (best_L >= 4) ? 1 : 2;
      if (t1 == 1 && o_.split_t1_cal) {
        const int8_t b = (best_L >= 5) ? 1 : 0;
        const float p_entry = std::clamp(best_p1 * t1_entry_cal(b), 0.05f, 0.98f);
        const float p_tail = t1_tail_prob(b);
        const int cap_k = o_.max_k;
        for (int k = 1; k < cap_k && best_pos + (k - 1) < N; k++) {
          cand[k] = hist_[best_pos + (k - 1)];
          raw_p[k] = (k == 1) ? best_p1 : p_tail;
          cp[k] = (k == 1) ? p_entry : p_tail;
          t1_bucket_of[k] = b;
          t1_is_tail_of[k] = (k == 1) ? 0 : 1;
          max_len = k + 1;
        }
      } else {
        const float cal = cal_factor(t1);
        float r_step = best_p1;
        float p_step = std::clamp(best_p1 * cal, 0.05f, 0.98f);
        const float decay = best_L >= 6 ? 0.99f : best_L >= 5 ? 0.94f : best_L >= 4 ? 0.88f : 0.76f;
        const int cap_k = (best_L == 3) ? std::min(o_.max_k, 4) : o_.max_k;
        for (int k = 1; k < cap_k && best_pos + (k - 1) < N; k++) {
          cand[k] = hist_[best_pos + (k - 1)];
          raw_p[k] = r_step;
          cp[k] = p_step;
          max_len = k + 1;
          r_step *= decay;
          p_step *= decay;
        }
      }
      tier_used = t1;
      if (best_L >= 4 || best_walked >= 2) last_prop_pos_ = best_pos;
    }

    // 1b) Tier 5: Near-copy 2-token Resync Cursor (JSON fields, Python templates, structured edits, RAG)!
    if (o_.use_resync && max_len == 1 && cursor_pos_ >= 1 && cursor_stale_ <= 18 && cursor_pos_ < N - 2) {
      int rpos = -1;
      const int32_t prev1 = at(end_p - 2);
      const int max_d = std::min(16, N - 2 - cursor_pos_);
      for (int d = 0; d <= max_d; d++) {
        int p = cursor_pos_ + d;
        if (p >= 1 && hist_[p] == cur_tok && hist_[p - 1] == prev1) { rpos = p + 1; break; }
      }
      if (rpos >= 0 && rpos < N) {
        const float cal = cal_factor(5);
        float r_step = 0.74f;
        float p_step = std::clamp(0.74f * cal, 0.08f, 0.92f);
        const float decay = 0.86f;
        const int cap_k = std::min(o_.max_k, 5);
        for (int k = 1; k < cap_k && rpos + (k - 1) < N; k++) {
          cand[k] = hist_[rpos + (k - 1)];
          raw_p[k] = r_step;
          cp[k] = p_step;
          max_len = k + 1;
          r_step *= decay;
          p_step *= decay;
        }
        tier_used = 5;
        last_prop_pos_ = rpos;
      }
    }

    // 1c) Tier 6: Tokenizer-aware byte-level + indentation-translating suffix matcher!
    // Catches Python/JSON indent shifts ("\n        " vs "\n    "), case/space shifts ("The" vs " the"),
    // and subword completions ("_sift" -> "up(heap, 0)", "postal" -> "_code\": \"")!
    if (o_.use_byte && tok_ && max_len == 1 && bytes_.size() >= 14 && !head_b6_.empty()) {
      const size_t B = bytes_.size();
      const size_t q0 = B - 6;
      const size_t idx = (size_t)hash6_ci(bytes_.data() + q0) & (kByteSize - 1);
      int cur = head_b6_[idx];
      int best_bm = -1, best_bL = 0, walked = 0;
      float best_score = 0.f;
      while (cur >= 0 && walked < 14) {
        if ((size_t)cur < q0 && (size_t)cur + 8 < B && eq6_ci(bytes_.data() + cur, bytes_.data() + q0)) {
          walked++;
          int bL = 6;
          while (bL < 36 && cur - (bL - 6) - 1 >= 0 && (int)q0 - (bL - 6) - 1 >= 0 &&
                 ascii_lo(bytes_[cur - (bL - 6) - 1]) == ascii_lo(bytes_[q0 - (bL - 6) - 1])) {
            bL++;
          }
          // Count exact-case trailing match bytes too
          int exact_tail = 0;
          while (exact_tail < 6 && bytes_[cur + 5 - exact_tail] == bytes_[q0 + 5 - exact_tail]) exact_tail++;
          if (bL >= 12 && exact_tail >= 5) {
            const float online_mul = (cur >= prompt_byte_end_) ? 2.2f : 1.0f;
            const float age = (float)(B - (size_t)(cur + 6));
            const float sc = (float)(bL * bL) * online_mul / (1.0f + 0.00004f * age);
            if (sc > best_score) { best_score = sc; best_bm = cur + 6; best_bL = bL; }
          }
        }
        cur = prev_b6_[cur];
      }
      if (best_bm > 0 && best_bL >= 12 && (size_t)best_bm < B) {
        const size_t cont_len = std::min<size_t>(32, B - (size_t)best_bm);
        std::string cont(bytes_.data() + best_bm, cont_len);
        // Indentation translation: measure current line's leading spaces and match line's leading spaces.
        const int cur_ind = line_indent(bytes_, B);
        const int old_ind = line_indent(bytes_, (size_t)best_bm);
        if (cur_ind >= 0 && old_ind >= 0 && cur_ind != old_ind) {
          std::string translated;
          translated.reserve(cont.size() + 16);
          for (size_t i = 0; i < cont.size(); ) {
            if (cont[i] == '\n') {
              translated.push_back('\n');
              i++;
              int sp = 0;
              while (i < cont.size() && cont[i] == ' ') { sp++; i++; }
              int adj = std::max(0, sp + (cur_ind - old_ind));
              translated.append((size_t)adj, ' ');
            } else {
              translated.push_back(cont[i++]);
            }
          }
          cont.swap(translated);
        }
        // Re-tokenize [prev1, cur_tok] + cont and verify alignment with cur_tok so BPE boundaries are exact!
        std::string_view p0 = tok_->piece(at(end_p - 2), false);
        std::string_view p1 = tok_->piece(cur_tok, false);
        std::string probe;
        probe.reserve(p0.size() + p1.size() + cont.size());
        probe.append(p0.data(), p0.size());
        probe.append(p1.data(), p1.size());
        probe.append(cont);
        auto toks_enc = tok_->encode(probe, false, false);
        int start_k = -1;
        if (toks_enc.size() >= 3 && toks_enc[0] == at(end_p - 2) && toks_enc[1] == cur_tok) start_k = 2;
        else if (toks_enc.size() >= 2 && toks_enc[0] == cur_tok) start_k = 1;
        if (start_k > 0) {
          const float cal = cal_factor(6);
          const float b_prior = best_bL >= 20 ? 0.86f : best_bL >= 16 ? 0.78f : 0.66f;
          float r_step = b_prior;
          float p_step = std::clamp(b_prior * cal, 0.08f, 0.92f);
          const float decay = best_bL >= 18 ? 0.90f : 0.80f;
          const int cap_k = std::min(o_.max_k, 4);
          for (int k = 1; k < cap_k && start_k + (k - 1) < (int)toks_enc.size(); k++) {
            cand[k] = toks_enc[start_k + (k - 1)];
            raw_p[k] = r_step;
            cp[k] = p_step;
            max_len = k + 1;
            r_step *= decay;
            p_step *= decay;
          }
          if (max_len > 1) tier_used = 6;
        }
      }
    }

    // 1d) Tier 8: Structural Line-Indentation Carry-Over (right after '\n' with 0 spaces emitted so far!)
    if (o_.use_indent && tok_ && max_len == 1 && at_line_start_ && cur_indent_ == 0 && !prev_was_dedent_) {
      int32_t ind_tok = -1;
      float p_ind = 0.f;
      if (prev_was_opener_ && last_open_indent_tok_ >= 0) {
        ind_tok = last_open_indent_tok_;
        p_ind = 0.72f;
      } else if (!prev_was_opener_ && last_non_ws_ != '}' && last_indent_tok_ >= 0) {
        ind_tok = last_indent_tok_;
        p_ind = 0.70f;
      }
      if (ind_tok >= 0) {
        cand[1] = ind_tok;
        raw_p[1] = p_ind;
        cp[1] = std::clamp(p_ind * cal_factor(8), 0.08f, 0.90f);
        tier_of[1] = 8;
        max_len = 2;
        tier_used = 8;
      }
    }
    for (int i = 1; i < max_len; i++) if (tier_of[i] == 0) tier_of[i] = tier_used;

    // 2) Extend or initialize with Smooth Margin-Tagged Top-4 Trigram / Bigram / Ident-Subword PPM backoff!
    if (max_len < o_.max_k) {
      int32_t prev2 = (max_len >= 2) ? cand[max_len - 2] : (end_p >= 2 ? at(end_p - 2) : -1);
      int32_t prev1 = cand[max_len - 1];
      while (max_len < o_.max_k) {
        int32_t nxt = -1;
        float p_raw = 0.f;
        int tr = 0;
        if (o_.use_trigram && prev2 >= 0) {
          const uint64_t tkey = ((uint64_t)(uint32_t)prev2 << 32) | (uint32_t)prev1;
          const auto& e = tri_[mix64(tkey) & (kTriSize - 1)];
          if (e.tag == (tkey ^ 0x9e3779b97f4a7c15ull) && e.total >= 1) {
            int bi = best_slot(e);
            if (max_len == 1 && c2_cand_ < 0 && bi >= 0) {
              int b2 = second_slot(e, bi);
              if (b2 >= 0) c2_cand_ = e.next[b2];
            }
            if (bi >= 0 && (o_.true_obs_gates ? (e.obs[bi] >= 2) : (e.cnt[bi] >= 2)) &&
                (float)e.cnt[bi] >= 0.60f * (float)e.total) {
              nxt = e.next[bi];
              float base_p = (float)e.cnt[bi] / ((float)e.total + 1.0f);
              if (e.forced[bi] > 0) {
                float fr = (float)e.forced[bi] / std::max(1.f, (float)e.cnt[bi]);
                p_raw = std::min(0.93f, base_p * (1.0f + 0.22f * fr));
              } else if (e.ambig[bi] > 0 && e.cnt[bi] < 6) {
                p_raw = base_p * 0.62f;  // only penalize genuinely low-margin (<0.9) ambiguous trigrams!
              } else {
                p_raw = base_p;
              }
              tr = 3;
            } else if (o_.use_rare && bi >= 0 && e.cnt[bi] == e.total && e.ambig[bi] == 0) {
              // Tier 7 (Rare-IDF trigram): unique 1-occurrence continuation after a rare identifier/noun token!
              const uint16_t u1 = uni_cnt_[(size_t)(uint32_t)prev1 & (kUniSize - 1)];
              const uint16_t u2 = uni_cnt_[(size_t)(uint32_t)prev2 & (kUniSize - 1)];
              if ((u1 >= 1 && u1 <= 5) || (u2 >= 1 && u2 <= 3 && u1 <= 16)) {
                nxt = e.next[bi];
                p_raw = (u1 <= 2) ? 0.78f : 0.66f;
                tr = 7;
              }
            }
          }
        }
        if (tr == 0 && o_.use_rare && tok_ && prev1 >= 0) {
          // Tier 7b: Mid-word subword identifier completion ("postal" -> "_code", "child" -> "pos", "Halv" -> "orsen")
          const uint64_t ikey = (uint64_t)(uint32_t)prev1 + 0x517cc1b727220a95ull;
          const auto& e = ident_[mix64(ikey) & (kIdentSize - 1)];
          if (e.tag == ikey && e.total >= 1) {
            int bi = best_slot(e);
            if (bi >= 0 && e.next[bi] >= 0 && e.ambig[bi] == 0 &&
                (float)e.cnt[bi] >= 0.80f * (float)e.total) {
              const bool multi_obs = o_.true_obs_gates ? (e.obs[bi] >= 2) : (e.cnt[bi] >= 2);
              if (multi_obs || (e.forced[bi] > 0 && tok_->piece(prev1, false).size() >= 5)) {
                nxt = e.next[bi];
                p_raw = multi_obs ? 0.82f : 0.70f;
                tr = 7;
              }
            }
          }
        }
        if (tr == 0 && o_.use_bigram && prev1 >= 0) {
          const uint64_t bkey = (uint64_t)(uint32_t)prev1 + 1ull;
          const auto& e = bi_[mix64(bkey) & (kBiSize - 1)];
          if (e.tag == bkey && e.total >= 1) {
            int bi = best_slot(e);
            if (max_len == 1 && c2_cand_ < 0 && bi >= 0) {
              int b2 = second_slot(e, bi);
              if (b2 >= 0) c2_cand_ = e.next[b2];
            }
            if (bi >= 0 && e.cnt[bi] >= 4 && (float)e.cnt[bi] >= 0.72f * (float)e.total &&
                (e.forced[bi] * 2 >= e.cnt[bi] ||
                 (e.ambig[bi] == 0 &&
                  (o_.true_obs_gates ? ((e.cnt[bi] == e.total && e.obs[bi] >= 4) || e.obs[bi] >= 8)
                                     : (e.cnt[bi] >= 8))))) {
              nxt = e.next[bi];
              float base_p = (float)e.cnt[bi] / ((float)e.total + 2.0f);
              float fr = (float)e.forced[bi] / std::max(1.f, (float)e.cnt[bi]);
              p_raw = std::min(0.88f, base_p * (0.92f + 0.16f * fr));
              tr = 4;
            } else if (o_.use_rare && bi >= 0 && e.cnt[bi] == e.total && e.ambig[bi] == 0) {
              // Tier 7 (Rare-IDF bigram): deterministic compound/identifier completion (e.g. "postal" -> "_code")!
              const uint16_t u1 = uni_cnt_[(size_t)(uint32_t)prev1 & (kUniSize - 1)];
              const size_t plen = tok_ ? tok_->piece(prev1, false).size() : 4;
              const bool multi_obs = o_.true_obs_gates ? (e.obs[bi] >= 2) : (e.total >= 2);
              const bool long_rare_ok = tok_ ? (u1 <= 2 && plen >= 5) : false;
              if (u1 >= 1 && u1 <= 4 && plen >= 4 && (multi_obs || long_rare_ok)) {
                nxt = e.next[bi];
                p_raw = multi_obs ? 0.76f : 0.62f;
                tr = 7;
              }
            }
          }
        }
        if (tr == 0) break;
        const float p_cal = std::clamp(p_raw * cal_factor(tr), 0.02f, 0.94f);
        cand[max_len] = nxt;
        raw_p[max_len] = p_raw;
        cp[max_len] = p_cal;
        tier_of[max_len] = tr;
        if (tier_used == 0) tier_used = tr;
        prev2 = prev1;
        prev1 = nxt;
        max_len++;
      }
    }

    if (max_len <= 1) return 1;

    // 3) Optimal K selection via split hit/miss cost-model DP (non-compounding +2.5% win required over K=1!)
    const float base_rate = 1.0f / cost_hit_[1];
    const int max_seen = extrap_cost_ ? max_seen_k() : 1;
    int best_k = 1;
    float best_rate = base_rate;
    float reach = 1.0f;
    float e_toks = 1.0f;
    for (int k = 2; k <= max_len; k++) {
      reach *= cp[k - 1];
      e_toks += reach;
      float e_cost;
      if (extrap_cost_) {
        const float eff_hit = effective_cost_hit(k, max_seen);
        const float eff_miss = effective_cost_miss(k, max_seen);
        const float acc_frac = std::clamp((e_toks - 1.0f) / (float)(k - 1), 0.0f, 1.0f);
        e_cost = acc_frac * eff_hit + (1.0f - acc_frac) * eff_miss;
      } else {
        e_cost = reach * cost_hit_[k] + (1.0f - reach) * cost_miss_[k];
      }
      const float rate = e_toks / e_cost;
      if (!o_.adaptive) {
        if (reach >= 0.40f) best_k = k;
      } else if (rate > best_rate && rate > base_rate * 1.025f) {
        best_rate = rate;
        best_k = k;
      }
    }

    if (best_k == 1) { tier_used = 0; last_prop_pos_ = -1; return 1; }
    for (int i = 0; i < best_k; i++) {
      out_toks[i] = cand[i];
      if (out_p) out_p[i] = cp[i];
      last_tier_of_[i] = tier_of[i];
      last_raw_p_[i] = raw_p[i];
      last_t1_bucket_[i] = t1_bucket_of[i];
      last_t1_is_tail_[i] = t1_is_tail_of[i];
    }
    return best_k;
  }

  // Record live step timing, per-position tier calibration feedback, and advance/expire the resync cursor.
  void record_step(int k, int keep, double step_ms, int tier_used, const float* pred_p = nullptr) {
    if (last_prop_pos_ >= 0 && (tier_used == 1 || tier_used == 2 || tier_used == 5)) {
      if (keep >= 2) {
        cursor_pos_ = last_prop_pos_ + (keep - 1);
        cursor_stale_ = 0;
      } else if (cursor_pos_ >= 0) {
        cursor_pos_ += 1;
        cursor_stale_++;
      }
    } else if (cursor_pos_ >= 0) {
      cursor_pos_ += keep;
      cursor_stale_ += keep;
      if (cursor_stale_ > 38) cursor_pos_ = -1;
    }

    if (k >= 1 && k <= 8 && step_ms > 5.0 && step_ms < 1000.0) {
      if (k == 1) {
        const float alpha = k_seen_[1] < 8 ? (1.0f / (float)(k_seen_[1] + 2)) : 0.12f;
        float clamped = std::min((float)step_ms, cost_hit_[1] * 1.50f);
        cost_hit_[1] = cost_miss_[1] = (1.0f - alpha) * cost_hit_[1] + alpha * clamped;
        if (norm_curve_) {
          bool any_locked = false;
          for (int j = 2; j <= 8; j++) {
            if (k_seen_[j] > 0) { any_locked = true; break; }
          }
          if (!any_locked) {
            ref_k1_ms_ = cost_hit_[1];
          } else if (warmup_steps_ > 0 && ref_k1_ms_ > 0.0f &&
                     std::fabs(cost_hit_[1] - ref_k1_ms_) > 0.25f * ref_k1_ms_) {
            const float scale = cost_hit_[1] / ref_k1_ms_;
            for (int j = 2; j <= 8; j++) {
              cost_hit_[j] *= scale;
              cost_miss_[j] *= scale;
            }
            ref_k1_ms_ = cost_hit_[1];
          }
          for (int j = 2; j <= 8; j++) {
            if (k_seen_[j] == 0) {
              cost_hit_[j] = cost_hit_[1] * kHitRatio[j];
              cost_miss_[j] = cost_hit_[1] * kMissRatio[j];
            }
          }
        }
      } else {
        if (extrap_cost_) {
          const int min_k1 = std::max(1, warmup_steps_);
          if (k_seen_[k] == 0 && k_seen_[1] >= min_k1) {
            const int max_seen = max_seen_k();
            if (max_seen >= 2 && k > max_seen) {
              cost_hit_[k] = effective_cost_hit(k, max_seen);
              cost_miss_[k] = effective_cost_miss(k, max_seen);
            }
          }
          const float w_hit = std::clamp((float)(keep - 1) / (float)(k - 1), 0.0f, 1.0f);
          const float w_miss = 1.0f - w_hit;
          if (w_hit > 0.0f) {
            const float a_hit = 0.12f * w_hit;
            const float clamped = std::min((float)step_ms, cost_hit_[k] * 1.45f);
            cost_hit_[k] = (1.0f - a_hit) * cost_hit_[k] + a_hit * clamped;
          }
          if (w_miss > 0.0f) {
            const float a_miss = 0.12f * w_miss;
            const float clamped = std::min((float)step_ms, cost_miss_[k] * 1.45f);
            cost_miss_[k] = (1.0f - a_miss) * cost_miss_[k] + a_miss * clamped;
          }
        } else {
          float& dst = (keep == k) ? cost_hit_[k] : cost_miss_[k];
          float clamped = std::min((float)step_ms, dst * 1.45f);
          dst = 0.88f * dst + 0.12f * clamped;
        }
      }
      if (k == 1 || k_seen_[1] >= warmup_steps_) k_seen_[k]++;
    }
    if (k <= 1) return;
    const int props = k - 1;
    const int hits = keep - 1;
    const int reached = std::min(props, hits + 1);
    for (int j = 1; j <= props; j++) {
      int tr = (last_tier_of_[j] >= 1 && last_tier_of_[j] < kNumTiers) ? last_tier_of_[j] : tier_used;
      if (tr < 1 || tr >= kNumTiers) continue;
      tier_props_[tr]++;
      if (j <= hits) tier_hits_[tr]++;
      if (j <= reached) {
        const float pj = (o_.raw_prob_cal && last_raw_p_[j] > 0.0f)
                             ? last_raw_p_[j]
                             : (pred_p ? pred_p[j] : 0.45f);
        const float hj = (j <= hits) ? 1.0f : 0.0f;
        if (tr == 1 && o_.split_t1_cal) {
          const int8_t b = (j < 8) ? last_t1_bucket_[j] : -1;
          if (b == 0 || b == 1) {
            if (last_t1_is_tail_[j] == 0) {
              t1_entry_pred_sum_[b] = 0.92f * t1_entry_pred_sum_[b] + pj;
              t1_entry_hit_sum_[b] = 0.92f * t1_entry_hit_sum_[b] + hj;
            } else {
              t1_tail_obs_sum_[b] = 0.92f * t1_tail_obs_sum_[b] + 1.0f;
              t1_tail_hit_sum_[b] = 0.92f * t1_tail_hit_sum_[b] + hj;
            }
          } else {
            // Safe fallback when record_step() is invoked directly without a prior propose().
            for (int fb = 0; fb < 2; fb++) {
              if (j == 1) {
                t1_entry_pred_sum_[fb] = 0.92f * t1_entry_pred_sum_[fb] + pj;
                t1_entry_hit_sum_[fb] = 0.92f * t1_entry_hit_sum_[fb] + hj;
              } else {
                t1_tail_obs_sum_[fb] = 0.92f * t1_tail_obs_sum_[fb] + 1.0f;
                t1_tail_hit_sum_[fb] = 0.92f * t1_tail_hit_sum_[fb] + hj;
              }
            }
          }
        } else {
          tier_pred_sum_[tr] = 0.92f * tier_pred_sum_[tr] + pj;
          tier_hit_sum_[tr] = 0.92f * tier_hit_sum_[tr] + hj;
        }
      }
    }
  }

  void record_c2_check(int32_t true_next) {
    if (c2_cand_ >= 0) { c2_checks_++; if (true_next == c2_cand_) c2_hits_++; }
  }
  long c2_hits() const { return c2_hits_; }
  long c2_checks() const { return c2_checks_; }

  long tier_props(int t) const { return (t >= 1 && t < kNumTiers) ? tier_props_[t] : 0; }
  long tier_hits(int t) const { return (t >= 1 && t < kNumTiers) ? tier_hits_[t] : 0; }
  float t1_entry_cal(int bucket) const {
    if (!o_.adaptive || bucket < 0 || bucket > 1) return 1.0f;
    return std::clamp(t1_entry_hit_sum_[bucket] / std::max(t1_entry_pred_sum_[bucket], 1.0f), 0.35f, 1.35f);
  }
  float t1_tail_prob(int bucket) const {
    if (bucket < 0 || bucket > 1) return 0.85f;
    if (!o_.adaptive) return (bucket == 1) ? 0.90f : 0.80f;
    return std::clamp(t1_tail_hit_sum_[bucket] / std::max(t1_tail_obs_sum_[bucket], 1.0f), 0.05f, 0.98f);
  }
  float cost_ms(int k) const { return (k >= 1 && k <= 8) ? cost_hit_[k] : 0.f; }
  float cost_miss_ms(int k) const { return (k >= 1 && k <= 8) ? cost_miss_[k] : 0.f; }
  float effective_cost_ms(int k) const {
    return (k >= 1 && k <= 8) ? effective_cost_hit(k, extrap_cost_ ? max_seen_k() : 1) : 0.f;
  }
  float effective_cost_miss_ms(int k) const {
    return (k >= 1 && k <= 8) ? effective_cost_miss(k, extrap_cost_ ? max_seen_k() : 1) : 0.f;
  }
  bool norm_curve_enabled() const { return norm_curve_; }
  bool extrap_cost_enabled() const { return extrap_cost_; }
  int warmup_steps() const { return warmup_steps_; }

  int cursor_pos() const { return cursor_pos_; }
  int cursor_stale() const { return cursor_stale_; }
  int last_prop_pos() const { return last_prop_pos_; }

  bool state_equals(const SpecDrafter& o) const {
    return hist_ == o.hist_ && prev_occ_ == o.prev_occ_ && head3_ == o.head3_ &&
           bytes_ == o.bytes_ && prev_b6_ == o.prev_b6_ && head_b6_ == o.head_b6_ &&
           tri_ == o.tri_ && bi_ == o.bi_ && ident_ == o.ident_ && uni_cnt_ == o.uni_cnt_ &&
           at_line_start_ == o.at_line_start_ && prev_was_opener_ == o.prev_was_opener_ &&
           prev_was_dedent_ == o.prev_was_dedent_ && line_has_code_ == o.line_has_code_ &&
           cur_indent_ == o.cur_indent_ && last_non_ws_ == o.last_non_ws_ &&
           last_indent_tok_ == o.last_indent_tok_ && last_open_indent_tok_ == o.last_open_indent_tok_ &&
           prompt_end_ == o.prompt_end_ && prompt_byte_end_ == o.prompt_byte_end_ &&
           cursor_pos_ == o.cursor_pos_ && cursor_stale_ == o.cursor_stale_ &&
           last_prop_pos_ == o.last_prop_pos_;
  }

 private:
  // Measured warm wall-time curves (ms/step @ 45.4 GiB M5 Pro after Wave 9C/10C) and dimensionless ratios vs K=1 (39.0 ms):
  static constexpr float kBaseK1Ms = 39.0f;
  static constexpr float kLegacyHits[9] = {0.f, 39.0f, 50.5f, 62.0f, 74.0f, 90.0f, 107.0f, 125.0f, 143.0f};
  static constexpr float kLegacyMiss[9] = {0.f, 39.0f, 58.0f, 71.0f, 85.0f, 102.0f, 120.0f, 138.0f, 156.0f};
  static constexpr float kHitRatio[9] = {
      0.f,
      39.0f / kBaseK1Ms, 50.5f / kBaseK1Ms, 62.0f / kBaseK1Ms, 74.0f / kBaseK1Ms,
      90.0f / kBaseK1Ms, 107.0f / kBaseK1Ms, 125.0f / kBaseK1Ms, 143.0f / kBaseK1Ms,
  };
  static constexpr float kMissRatio[9] = {
      0.f,
      39.0f / kBaseK1Ms, 58.0f / kBaseK1Ms, 71.0f / kBaseK1Ms, 85.0f / kBaseK1Ms,
      102.0f / kBaseK1Ms, 120.0f / kBaseK1Ms, 138.0f / kBaseK1Ms, 156.0f / kBaseK1Ms,
  };
  static constexpr int kNumTiers = 9;           // 0=none, 1=S4+, 2=S3+, 3=Tri, 4=Bi, 5=Rs, 6=Byte, 7=Rare/Ident, 8=Ind
  static constexpr size_t kSufSize  = 1 << 18;  // 262K 3-gram heads
  static constexpr size_t kTriSize  = 1 << 18;  // 262K top-4 trigram buckets
  static constexpr size_t kBiSize   = 1 << 16;  // 65K top-4 bigram buckets
  static constexpr size_t kIdentSize = 1 << 15; // 32K mid-word subword identifier buckets
  static constexpr size_t kByteSize = 1 << 18;  // 262K 6-byte suffix heads
  static constexpr size_t kUniSize  = 1 << 17;  // 131K unigram counts (covers 129K DeepSeek vocab with 0 collisions!)

  struct Top4Entry {
    uint64_t tag = 0;
    int32_t next[4] = {-1, -1, -1, -1};
    uint16_t cnt[4] = {0, 0, 0, 0};
    uint16_t forced[4] = {0, 0, 0, 0};
    uint16_t ambig[4] = {0, 0, 0, 0};
    uint32_t total = 0;
    uint8_t obs[4] = {0, 0, 0, 0};
    bool operator==(const Top4Entry&) const = default;
  };
  static_assert(sizeof(Top4Entry) == 56, "Top4Entry must remain 56 bytes (obs[4] fits in tail padding)");

  enum class TableId : uint8_t { Bi = 0, Tri = 1, Ident = 2 };

  struct Top4Undo {
    Top4Entry prev;
    uint32_t idx = 0;
    TableId table = TableId::Bi;
  };

  struct IndentState {
    bool at_line_start = false;
    bool prev_was_opener = false;
    bool prev_was_dedent = false;
    bool line_has_code = false;
    int cur_indent = 0;
    char last_non_ws = 0;
    int32_t last_indent_tok = -1;
    int32_t last_open_indent_tok = -1;
  };

  static inline bool is_id_ch(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
  }
  static inline bool is_ident_head(std::string_view pc) {
    if (pc.size() < 2) return false;
    int n_id = 0;
    for (char c : pc) if (is_id_ch(c)) n_id++;
    return n_id >= 2 && is_id_ch(pc.back());
  }
  static inline bool is_ident_cont(std::string_view pc) {
    if (pc.empty() || !is_id_ch(pc[0])) return false;
    for (char c : pc) if (!is_id_ch(c)) return false;
    return true;
  }
  static inline bool is_pure_spaces(std::string_view pc) {
    if (pc.size() < 2) return false;
    for (char c : pc) if (c != ' ') return false;
    return true;
  }
  static inline uint8_t ascii_lo(char c) {
    return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : (uint8_t)c;
  }
  static inline uint64_t hash6_ci(const char* p) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < 6; i++) h = (h ^ ascii_lo(p[i])) * 1099511628211ull;
    return h ^ (h >> 32);
  }
  static inline bool eq6_ci(const char* a, const char* b) {
    for (int i = 0; i < 6; i++) if (ascii_lo(a[i]) != ascii_lo(b[i])) return false;
    return true;
  }
  static inline int line_indent(const std::string& s, size_t pos) {
    if (pos == 0 || pos > s.size()) return -1;
    size_t i = pos;
    while (i > 0 && s[i - 1] != '\n') i--;
    if (i == 0 && s[0] != ' ') return 0;
    int sp = 0;
    while (i + (size_t)sp < pos && s[i + (size_t)sp] == ' ') sp++;
    return sp;
  }
  static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  }
  static inline uint64_t hash3(int32_t a, int32_t b, int32_t c) {
    uint64_t h = 1469598103934665603ull;
    h = (h ^ (uint32_t)a) * 1099511628211ull;
    h = (h ^ (uint32_t)b) * 1099511628211ull;
    h = (h ^ (uint32_t)c) * 1099511628211ull;
    return h ^ (h >> 32);
  }
  static inline void update_top4(Top4Entry& e, uint64_t tag, int32_t tok, uint16_t w, uint16_t fw, uint16_t aw) {
    if (e.tag != tag) {
      e.tag = tag;
      e.next[0] = tok; e.cnt[0] = w; e.forced[0] = fw; e.ambig[0] = aw; e.obs[0] = 1;
      e.next[1] = e.next[2] = e.next[3] = -1;
      e.cnt[1] = e.cnt[2] = e.cnt[3] = 0;
      e.forced[1] = e.forced[2] = e.forced[3] = 0;
      e.ambig[1] = e.ambig[2] = e.ambig[3] = 0;
      e.obs[1] = e.obs[2] = e.obs[3] = 0;
      e.total = w;
      return;
    }
    if (e.total > 30000) {
      e.total >>= 1;
      for (int i = 0; i < 4; i++) {
        e.cnt[i] >>= 1;
        e.forced[i] >>= 1;
        e.ambig[i] >>= 1;
        if (e.obs[i] > 0) e.obs[i] = (uint8_t)std::max<uint8_t>(1u, (uint8_t)(e.obs[i] >> 1));
      }
    }
    e.total += w;
    int min_i = 0;
    for (int i = 0; i < 4; i++) {
      if (e.next[i] == tok) {
        e.cnt[i] = (uint16_t)std::min<uint32_t>(65000u, (uint32_t)e.cnt[i] + w);
        e.forced[i] = (uint16_t)std::min<uint32_t>(65000u, (uint32_t)e.forced[i] + fw);
        e.ambig[i] = (uint16_t)std::min<uint32_t>(65000u, (uint32_t)e.ambig[i] + aw);
        if (e.obs[i] < 255u) e.obs[i]++;
        return;
      }
      if (e.cnt[i] == 0) {
        e.next[i] = tok; e.cnt[i] = w; e.forced[i] = fw; e.ambig[i] = aw; e.obs[i] = 1;
        return;
      }
      if (e.cnt[i] < e.cnt[min_i]) min_i = i;
    }
    if (w >= e.cnt[min_i]) {
      e.next[min_i] = tok; e.cnt[min_i] = w; e.forced[min_i] = fw; e.ambig[min_i] = aw; e.obs[min_i] = 1;
    } else {
      e.cnt[min_i] = (uint16_t)(e.cnt[min_i] - 1);
    }
  }
  static inline int best_slot(const Top4Entry& e) {
    int bi = -1;
    uint16_t bc = 0;
    for (int i = 0; i < 4; i++) if (e.cnt[i] > bc) { bc = e.cnt[i]; bi = i; }
    return bi;
  }
  static inline int second_slot(const Top4Entry& e, int best) {
    int b2 = -1;
    uint16_t bc = 0;
    for (int i = 0; i < 4; i++) if (i != best && e.cnt[i] > bc) { bc = e.cnt[i]; b2 = i; }
    return b2;
  }
  int max_seen_k() const {
    for (int j = 8; j >= 2; j--) {
      if (k_seen_[j] > 0) return j;
    }
    return 1;
  }
  float effective_cost_hit(int k, int max_seen) const {
    if (!extrap_cost_ || k_seen_[k] > 0 || max_seen < 2 || k <= max_seen) return cost_hit_[k];
    const float c1 = std::max(cost_hit_[1], 1e-3f);
    const float raw_slope = (cost_hit_[max_seen] - c1) / (float)(max_seen - 1);
    const float slope = std::clamp(raw_slope, c1 * 0.05f, c1 * 1.0f);
    return cost_hit_[max_seen] + slope * (float)(k - max_seen);
  }
  float effective_cost_miss(int k, int max_seen) const {
    if (!extrap_cost_ || k_seen_[k] > 0 || max_seen < 2 || k <= max_seen) return cost_miss_[k];
    const float c1 = std::max(cost_hit_[1], 1e-3f);
    const float raw_slope = (cost_hit_[max_seen] - c1) / (float)(max_seen - 1);
    const float slope = std::clamp(raw_slope, c1 * 0.05f, c1 * 1.0f);
    const float eff_hit = cost_hit_[max_seen] + slope * (float)(k - max_seen);
    return std::max(eff_hit, cost_miss_[max_seen] + slope * (float)(k - max_seen));
  }
  float cal_factor(int tier) const {
    if (!o_.adaptive || tier < 1 || tier >= kNumTiers) return 1.0f;
    return std::clamp(tier_hit_sum_[tier] / std::max(tier_pred_sum_[tier], 1.0f), 0.35f, 1.35f);
  }

  Options o_;
  const tok::Tokenizer* tok_ = nullptr;
  std::vector<int32_t> hist_;
  std::vector<int> prev_occ_;
  std::vector<int> head3_;
  std::string bytes_;
  std::vector<int> prev_b6_;
  std::vector<int> head_b6_;
  std::vector<Top4Entry> tri_;
  std::vector<Top4Entry> bi_;
  std::vector<Top4Entry> ident_;
  std::vector<uint16_t> uni_cnt_;
  bool at_line_start_ = false;
  bool prev_was_opener_ = false;
  bool prev_was_dedent_ = false;
  bool line_has_code_ = false;
  int cur_indent_ = 0;
  char last_non_ws_ = 0;
  int32_t last_indent_tok_ = -1;
  int32_t last_open_indent_tok_ = -1;
  mutable int last_tier_of_[8] = {};
  mutable float last_raw_p_[8] = {};
  mutable int8_t last_t1_bucket_[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  mutable uint8_t last_t1_is_tail_[8] = {};
  int prompt_end_ = 0;
  int prompt_byte_end_ = 0;
  int cursor_pos_ = -1;
  int cursor_stale_ = 0;
  mutable int last_prop_pos_ = -1;
  mutable int32_t c2_cand_ = -1;
  long c2_checks_ = 0, c2_hits_ = 0;
  float cost_hit_[9] = {};
  float cost_miss_[9] = {};
  int k_seen_[9] = {};
  bool norm_curve_ = true;
  bool extrap_cost_ = false;
  int warmup_steps_ = 4;
  float ref_k1_ms_ = kBaseK1Ms;
  long tier_props_[kNumTiers] = {};
  long tier_hits_[kNumTiers] = {};
  float tier_pred_sum_[kNumTiers] = {};
  float tier_hit_sum_[kNumTiers] = {};
  float t1_entry_pred_sum_[2] = {};
  float t1_entry_hit_sum_[2] = {};
  float t1_tail_obs_sum_[2] = {};
  float t1_tail_hit_sum_[2] = {};
  bool ckpt_valid_ = false;
  bool ckpt_overflowed_ = false;
  size_t ckpt_len_ = 0;
  size_t ckpt_byte_len_ = 0;
  IndentState ckpt_indent_{};
  std::vector<Top4Undo> undo_top4_;
  std::vector<uint8_t> undo_uni_inc_;
};

}  // namespace ms::ds41
