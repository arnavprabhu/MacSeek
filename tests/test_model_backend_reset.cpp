// Regression tests for ModelBackend::generate() KV state reset on prefill errors:
//   - Healthy prefix reuse and O(1) rollback checkpoint preservation
//   - Single-stage prefill() failure (greedy / CPU logits) resets m_, clears hist_/ckpt_/context_used_
//   - Single-stage prefill_topk() failure resets m_, clears hist_/ckpt_/context_used_
//   - Two-stage prefill (cut > cached): stage-1 prefill() failure resets m_ and clears hist_/ckpt_/context_used_
//   - Two-stage prefill (cut > cached): stage-2 run_tail_prefill() failure (after ckpt_ was updated) resets m_
//     and clears hist_/ckpt_/context_used_
//   - Multimodal slice_vl() failure before stage-1 prefill resets m_ and clears hist_/ckpt_/context_used_
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "app/model_backend.hpp"
#include "model/ds41.hpp"
#include "store/experts.hpp"
#include "store/io_pool.hpp"
#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

// Include the real ModelBackend implementation directly so this test exercises the actual
// ModelBackend::generate() and ModelBackend::reset_kv_state() logic on CPU (Linux & macOS).
#include "app/model_backend.mm"

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(c)                                                                       \
  do {                                                                                 \
    if (c) {                                                                           \
      g_pass++;                                                                        \
    } else {                                                                           \
      g_fail++;                                                                        \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                     \
    }                                                                                  \
  } while (0)

#define CHECK_EQ(a, b)                                                                 \
  do {                                                                                 \
    auto _a = (a);                                                                     \
    auto _b = (b);                                                                     \
    if (_a == _b) {                                                                    \
      g_pass++;                                                                        \
    } else {                                                                           \
      g_fail++;                                                                        \
      fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b);           \
    }                                                                                  \
  } while (0)

struct FakeModelControl {
  int max_pos = 1024;
  int vocab = 264;
  int dim = 64;
  int32_t eos_id = 1;
  int32_t reply_tok = 65;  // 'A'

  int fail_prefill_on_call = 0;       // 1-based call index to fail in prefill() (0 = never)
  int fail_prefill_topk_on_call = 0;  // 1-based call index to fail in prefill_topk() (0 = never)
  int partial_advance_on_fail = 2;    // simulate chunked prefill advancing pos_ before returning -1

  int reset_calls = 0;
  int prefill_calls = 0;
  int prefill_topk_calls = 0;
  int checkpoint_calls = 0;
  int rollback_calls = 0;
  int last_pos = 0;
  std::vector<int> pos_before_prefill;
  std::vector<float> logits;

  void clear_counters() {
    fail_prefill_on_call = 0;
    fail_prefill_topk_on_call = 0;
    reset_calls = 0;
    prefill_calls = 0;
    prefill_topk_calls = 0;
    checkpoint_calls = 0;
    rollback_calls = 0;
    pos_before_prefill.clear();
  }
};

FakeModelControl g_ctrl;

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Minimal deterministic stubs for ds41::Model & ExpertCache (linked only into this CPU test binary)
// ---------------------------------------------------------------------------------------------------------------
namespace ms {

struct ExpertCache::Impl {};
ExpertCache::ExpertCache(const ExpertLayout& layout, const ExpertCacheOptions& o) : L_(layout), o_(o) {}
ExpertCache::~ExpertCache() = default;
LayerStats ExpertCache::total_stats() const { return {}; }
int ExpertCache::n_pinned() const { return 0; }

Weights::~Weights() = default;
const WTensor* Weights::find(const std::string&) const { return nullptr; }
TokenEmbd::~TokenEmbd() = default;

namespace ds41 {
VisionEncoder::~VisionEncoder() = default;
bool VisionEncoder::validate_for_model_dim(int, std::string*) const { return true; }
bool VisionEncoder::inspect_image_header(const uint8_t*, size_t, int&, int&, std::string* err, bool* over_budget) const {
  if (over_budget) *over_budget = false;
  if (err) *err = "vision header inspection unavailable in CPU reset stub";
  return false;
}
void VisionEncoder::plan_grid(int width, int height, int& n_llm_h, int& n_llm_w, int& best_h, int& best_w) const {
  best_w = width > 0 ? width : 14;
  best_h = height > 0 ? height : 14;
  n_llm_w = 1;
  n_llm_h = 1;
}
}  // namespace ds41

namespace server {
bool prepare_multimodal_images(const ds41::VisionEncoder*, int, const std::vector<json::Value>&,
                               const std::vector<int32_t>& raw_ids, std::vector<int32_t>& expanded_ids,
                               std::vector<ImageAttachment>& out_atts, std::string*, int*) {
  expanded_ids = raw_ids;
  out_atts.clear();
  return true;
}
}  // namespace server

namespace ds41 {

struct Model::Impl {
  MemStatus mem_base{};
};

ModelOptions ModelOptions::from_env() { return {}; }

Model::Model(const ModelOptions& o) : p_(std::make_unique<Impl>()), o_(o) {
  cfg_.vocab = g_ctrl.vocab;
  cfg_.dim = g_ctrl.dim;
  pos_ = 0;
  kv_epoch_ = 0;
  g_ctrl.last_pos = 0;
  g_ctrl.logits.assign((size_t)cfg_.vocab, 0.f);
  if (g_ctrl.reply_tok >= 0 && g_ctrl.reply_tok < cfg_.vocab) g_ctrl.logits[g_ctrl.reply_tok] = 10.f;
  ExpertLayout layout;
  ExpertCacheOptions eco;
  cache_ = std::make_unique<ExpertCache>(layout, eco);
}

Model::~Model() = default;

int Model::max_pos() const { return g_ctrl.max_pos; }

void Model::warmup_verify(int) {}

void Model::reset() {
  pos_ = 0;
  kv_epoch_++;
  g_ctrl.reset_calls++;
  g_ctrl.last_pos = 0;
}

int32_t Model::prefill(const int32_t*, int n, float*, float* logits_last, const VlSpan*, int, float, uint64_t) {
  g_ctrl.prefill_calls++;
  g_ctrl.pos_before_prefill.push_back(pos_);
  if (g_ctrl.fail_prefill_on_call > 0 && g_ctrl.prefill_calls == g_ctrl.fail_prefill_on_call) {
    // Simulate multi-chunk prefill partially advancing pos_ before returning -1.
    pos_ += std::min(n, g_ctrl.partial_advance_on_fail);
    g_ctrl.last_pos = pos_;
    return -1;
  }
  pos_ += n;
  g_ctrl.last_pos = pos_;
  if (logits_last) std::memcpy(logits_last, g_ctrl.logits.data(), (size_t)cfg_.vocab * sizeof(float));
  return g_ctrl.reply_tok;
}

int32_t Model::prefill_topk(const int32_t*, int n, int k, float, TopKOut& out, const VlSpan*, int) {
  g_ctrl.prefill_topk_calls++;
  g_ctrl.pos_before_prefill.push_back(pos_);
  if (g_ctrl.fail_prefill_topk_on_call > 0 && g_ctrl.prefill_topk_calls == g_ctrl.fail_prefill_topk_on_call) {
    pos_ += std::min(n, g_ctrl.partial_advance_on_fail);
    g_ctrl.last_pos = pos_;
    return -1;
  }
  pos_ += n;
  g_ctrl.last_pos = pos_;
  out = TopKOut{};
  out.k = std::max(1, std::min(k, 64));
  out.ids[0] = (uint32_t)g_ctrl.reply_tok;
  out.vals[0] = 10.f;
  out.lse = 10.f;
  return g_ctrl.reply_tok;
}

int32_t Model::decode(int32_t, float* logits, float, uint64_t) {
  pos_ += 1;
  g_ctrl.last_pos = pos_;
  if (logits) std::memcpy(logits, g_ctrl.logits.data(), (size_t)cfg_.vocab * sizeof(float));
  return g_ctrl.eos_id;
}

int32_t Model::decode_topk(int32_t, int k, float, TopKOut& out) {
  pos_ += 1;
  g_ctrl.last_pos = pos_;
  out = TopKOut{};
  out.k = std::max(1, std::min(k, 64));
  out.ids[0] = (uint32_t)g_ctrl.eos_id;
  out.vals[0] = 10.f;
  out.lse = 10.f;
  return g_ctrl.eos_id;
}

int Model::verify_step(const int32_t*, int, int32_t* out_toks, float* out_margins, const float*) {
  pos_ += 1;
  g_ctrl.last_pos = pos_;
  out_toks[0] = g_ctrl.eos_id;
  if (out_margins) out_margins[0] = 1.f;
  return 1;
}

const float* Model::last_logits() const { return g_ctrl.logits.data(); }

std::shared_ptr<RollbackCheckpoint> Model::checkpoint() const {
  g_ctrl.checkpoint_calls++;
  auto ck = std::make_shared<RollbackCheckpoint>();
  ck->pos = pos_;
  ck->epoch = kv_epoch_;
  return ck;
}

bool Model::rollback(RollbackCheckpoint& ckpt) {
  g_ctrl.rollback_calls++;
  if (ckpt.epoch != kv_epoch_ || pos_ < ckpt.pos) return false;
  pos_ = ckpt.pos;
  kv_epoch_++;
  ckpt.epoch = kv_epoch_;
  g_ctrl.last_pos = pos_;
  return true;
}

const MemStatus& Model::mem_base() const { return p_->mem_base; }
bool Model::mem_pressure() const { return false; }
bool Model::save_state(const std::string&) const { return false; }
bool Model::load_state(const std::string&) { return false; }
uint64_t Model::weights_fingerprint() const { return 0x123456789abcdef0ull; }

}  // namespace ds41
}  // namespace ms

namespace {

std::unique_ptr<ms::tok::Tokenizer> make_test_tokenizer() {
  ms::tok::VocabData v;
  v.model = "gpt2";
  v.pre = "deepseek-v3";
  v.tokens.push_back("<｜begin▁of▁sentence｜>");
  v.types.push_back(ms::tok::kTokControl);
  v.tokens.push_back("<｜end▁of▁sentence｜>");
  v.types.push_back(ms::tok::kTokControl);
  for (int x = 0, n = 0; x < 256; x++) {
    bool direct = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
    uint32_t cp = direct ? (uint32_t)x : (uint32_t)(256 + n++);
    std::string s;
    if (cp < 0x80) {
      s.push_back((char)cp);
    } else {
      s.push_back((char)(0xC0 | (cp >> 6)));
      s.push_back((char)(0x80 | (cp & 63)));
    }
    v.tokens.push_back(std::move(s));
    v.types.push_back(ms::tok::kTokNormal);
  }
  v.tokens.push_back("<｜User｜>");
  v.types.push_back(ms::tok::kTokControl);
  v.tokens.push_back("<｜Assistant｜>");
  v.types.push_back(ms::tok::kTokControl);
  v.tokens.push_back("<think>");
  v.types.push_back(ms::tok::kTokUserDefined);
  v.tokens.push_back("</think>");
  v.types.push_back(ms::tok::kTokUserDefined);
  v.bos = 0;
  v.eos = 1;

  auto tk = std::make_unique<ms::tok::Tokenizer>();
  std::string err;
  if (!tk->init(std::move(v), &err)) {
    fprintf(stderr, "make_test_tokenizer failed: %s\n", err.c_str());
    return nullptr;
  }
  return tk;
}

long long get_context_used(const ms::ModelBackend& be) {
  ms::json::Value v;
  std::string err;
  CHECK(ms::json::parse(be.status_json(), v, &err));
  return v["context_used"].as_int(-1);
}

void test_single_stage_prefill_error_resets_state(const ms::tok::Tokenizer& tk) {
  setenv("MACSEEK_SPEC", "0", 1);
  g_ctrl.clear_counters();
  ms::ModelBackend be(tk, "test-model");

  const std::vector<int32_t> p1 = {0, 10, 11, 12, 13};
  ms::server::GenParams gp;
  gp.max_tokens = 1;
  gp.temperature = 0.0;  // GPU greedy -> single-stage prefill()

  // Seed live state + checkpoint (cut == 0).
  auto fin1 = be.generate(p1, gp, [](int32_t) { return true; });
  CHECK(fin1 == ms::server::Finish::Length);
  CHECK_EQ(get_context_used(be), (long long)p1.size());
  CHECK_EQ(g_ctrl.last_pos, (int)p1.size());

  // Next request extends p1 (reusing prefix) but fails in prefill() after partial advance.
  const std::vector<int32_t> p2 = {0, 10, 11, 12, 13, 14, 15, 16};
  const int resets_before = g_ctrl.reset_calls;
  g_ctrl.fail_prefill_on_call = g_ctrl.prefill_calls + 1;
  auto fin2 = be.generate(p2, gp, [](int32_t) { return true; });
  CHECK(fin2 == ms::server::Finish::Error);
  CHECK_EQ(g_ctrl.reset_calls, resets_before + 1);
  CHECK_EQ(g_ctrl.last_pos, 0);
  CHECK_EQ(get_context_used(be), 0LL);

  // Follow-up request with the same prefix must NOT reuse stale hist_ or ckpt_ (cached_n == 0, pos == 0).
  g_ctrl.fail_prefill_on_call = 0;
  g_ctrl.pos_before_prefill.clear();
  auto fin3 = be.generate(p2, gp, [](int32_t) { return true; });
  CHECK(fin3 == ms::server::Finish::Length);
  CHECK_EQ(be.last_stats().cached_n, 0);
  CHECK(!g_ctrl.pos_before_prefill.empty());
  CHECK_EQ(g_ctrl.pos_before_prefill[0], 0);
  CHECK_EQ(get_context_used(be), (long long)p2.size());
}

void test_prefill_topk_error_resets_state(const ms::tok::Tokenizer& tk) {
  setenv("MACSEEK_SPEC", "0", 1);
  g_ctrl.clear_counters();
  ms::ModelBackend be(tk, "test-model");

  const std::vector<int32_t> p1 = {0, 20, 21, 22};
  ms::server::GenParams gp;
  gp.max_tokens = 1;
  gp.temperature = 0.8;
  gp.top_k = 16;  // selects GpuTopK -> prefill_topk()

  auto fin1 = be.generate(p1, gp, [](int32_t) { return true; });
  CHECK(fin1 == ms::server::Finish::Length);
  CHECK_EQ(get_context_used(be), (long long)p1.size());

  const std::vector<int32_t> p2 = {0, 20, 21, 22, 23, 24, 25};
  const int resets_before = g_ctrl.reset_calls;
  g_ctrl.fail_prefill_topk_on_call = g_ctrl.prefill_topk_calls + 1;
  auto fin2 = be.generate(p2, gp, [](int32_t) { return true; });
  CHECK(fin2 == ms::server::Finish::Error);
  CHECK_EQ(g_ctrl.reset_calls, resets_before + 1);
  CHECK_EQ(g_ctrl.last_pos, 0);
  CHECK_EQ(get_context_used(be), 0LL);

  g_ctrl.fail_prefill_topk_on_call = 0;
  auto fin3 = be.generate(p2, gp, [](int32_t) { return true; });
  CHECK(fin3 == ms::server::Finish::Length);
  CHECK_EQ(be.last_stats().cached_n, 0);
}

void test_two_stage_prefill_errors_reset_state_and_ckpt(const ms::tok::Tokenizer& tk) {
  setenv("MACSEEK_SPEC", "0", 1);
  g_ctrl.clear_counters();
  ms::ModelBackend be(tk, "test-model");

  const int32_t asst = tk.find_token("<｜Assistant｜>");
  CHECK(asst >= 0);

  // Prompt with <｜Assistant｜> in the middle so 0 < cut < prompt.size() (two-stage prefill).
  const std::vector<int32_t> p_base = {0, 30, 31, asst, 32, 33};
  ms::server::GenParams gp;
  gp.max_tokens = 1;
  gp.temperature = 0.0;

  // 1) Stage-1 prefill succeeds, sets ckpt_, then Stage-2 run_tail_prefill fails.
  //    reset_kv_state() must reset m_ AND clear the newly created ckpt_!
  g_ctrl.fail_prefill_on_call = 2;  // 1st call = stage-1 [0..cut), 2nd call = stage-2 [cut..end)
  const int resets_before_s2 = g_ctrl.reset_calls;
  auto fin_s2 = be.generate(p_base, gp, [](int32_t) { return true; });
  CHECK(fin_s2 == ms::server::Finish::Error);
  // 1 reset from initial full-reset branch + 1 reset from stage-2 prefill failure.
  CHECK_EQ(g_ctrl.reset_calls, resets_before_s2 + 2);
  CHECK_EQ(g_ctrl.last_pos, 0);
  CHECK_EQ(get_context_used(be), 0LL);

  // Next request sharing prefix up to `asst` must NOT rollback to the cleared ckpt_.
  g_ctrl.fail_prefill_on_call = 0;
  const int rollbacks_before = g_ctrl.rollback_calls;
  const std::vector<int32_t> p_next = {0, 30, 31, asst, 40, 41};
  auto fin_ok = be.generate(p_next, gp, [](int32_t) { return true; });
  CHECK(fin_ok == ms::server::Finish::Length);
  CHECK_EQ(g_ctrl.rollback_calls, rollbacks_before);
  CHECK_EQ(be.last_stats().cached_n, 0);
  CHECK_EQ(get_context_used(be), (long long)p_next.size());

  // 2) Now verify healthy checkpoint rollback still works when prefill succeeds.
  const std::vector<int32_t> p_branch = {0, 30, 31, asst, 50, 51};
  auto fin_rb = be.generate(p_branch, gp, [](int32_t) { return true; });
  CHECK(fin_rb == ms::server::Finish::Length);
  CHECK_EQ(g_ctrl.rollback_calls, rollbacks_before + 1);
  CHECK_EQ(be.last_stats().cached_n, 4);  // {0, 30, 31, asst}

  // 3) Stage-1 prefill failure on a new prompt with a later <｜Assistant｜>.
  const std::vector<int32_t> p_s1_fail = {0, 30, 31, asst, 50, 51, 52, asst, 60, 61};
  const int resets_before_s1 = g_ctrl.reset_calls;
  g_ctrl.fail_prefill_on_call = g_ctrl.prefill_calls + 1;
  auto fin_s1 = be.generate(p_s1_fail, gp, [](int32_t) { return true; });
  CHECK(fin_s1 == ms::server::Finish::Error);
  CHECK_EQ(g_ctrl.reset_calls, resets_before_s1 + 1);
  CHECK_EQ(g_ctrl.last_pos, 0);
  CHECK_EQ(get_context_used(be), 0LL);

  // Follow-up request must start cleanly from pos 0 with cached_n == 0.
  g_ctrl.fail_prefill_on_call = 0;
  auto fin_after_s1 = be.generate(p_branch, gp, [](int32_t) { return true; });
  CHECK(fin_after_s1 == ms::server::Finish::Length);
  CHECK_EQ(be.last_stats().cached_n, 0);
}

void test_slice_vl_error_resets_state(const ms::tok::Tokenizer& tk) {
  setenv("MACSEEK_SPEC", "0", 1);
  g_ctrl.clear_counters();
  ms::ModelBackend be(tk, "test-model");

  const int32_t asst = tk.find_token("<｜Assistant｜>");
  const std::vector<int32_t> p_seed = {0, 70, 71, asst, 72};
  ms::server::GenParams gp;
  gp.max_tokens = 1;
  gp.temperature = 0.0;
  CHECK(be.generate(p_seed, gp, [](int32_t) { return true; }) == ms::server::Finish::Length);
  CHECK_EQ(get_context_used(be), (long long)p_seed.size());

  // Malformed image attachment (null embeds with n_tokens > 0) triggers slice_vl failure in stage-1.
  ms::server::GenParams bad_gp = gp;
  ms::server::ImageAttachment bad_att;
  bad_att.start = 1;
  bad_att.n_tokens = 2;
  bad_att.embeds = nullptr;
  bad_att.embeds_len = 0;
  bad_gp.images.push_back(bad_att);

  const std::vector<int32_t> p_vl = {0, 80, 81, asst, 82};
  const int resets_before = g_ctrl.reset_calls;
  auto fin_vl = be.generate(p_vl, bad_gp, [](int32_t) { return true; });
  CHECK(fin_vl == ms::server::Finish::Error);
  CHECK(g_ctrl.reset_calls > resets_before);
  CHECK_EQ(g_ctrl.last_pos, 0);
  CHECK_EQ(get_context_used(be), 0LL);
}

}  // namespace

int main() {
  setenv("MACSEEK_PREFIX_CACHE", "0", 1);  // keep this test hermetic (no disk prefix snapshots)
  auto tk = make_test_tokenizer();
  if (!tk) return 1;

  test_single_stage_prefill_error_resets_state(*tk);
  test_prefill_topk_error_resets_state(*tk);
  test_two_stage_prefill_errors_reset_state_and_ckpt(*tk);
  test_slice_vl_error_resets_state(*tk);

  fprintf(stderr, "test_model_backend_reset: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
