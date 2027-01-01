// CPU integration tests for ModelBackend + disk prefix snapshots (MACSEEK_PREFIX_CACHE*):
//   - save at the chat-template cut point and restore after a simulated restart (cached_n, no re-prefill)
//   - image requests skip snapshot saving; text requests still save
//   - model identity mismatch rejects/cleans old snapshots instead of loading wrong KV state
//   - corrupt/truncated .ids files are rejected cleanly and the request falls back to full prefill
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#include "app/model_backend.hpp"
#include "model/ds41.hpp"
#include "store/experts.hpp"
#include "store/io_pool.hpp"
#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

// Include the real ModelBackend implementation directly so this test exercises the actual
// ModelBackend::generate() and prefix snapshot integration on CPU.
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

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 14695981039346656037ull) {
  const auto* p = (const uint8_t*)data;
  for (size_t i = 0; i < n; i++) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

struct FakeModelControl {
  int max_pos = 1024;
  int vocab = 264;
  int dim = 64;
  int32_t eos_id = 1;
  int32_t reply_tok = 65;  // 'A'
  int32_t hidden_reply_tok = 66;
  uint64_t weights_fp = 0x123456789abcdef0ull;
  int state_seed = 7;

  int reset_calls = 0;
  int prefill_calls = 0;
  int prefill_topk_calls = 0;
  int checkpoint_calls = 0;
  int rollback_calls = 0;
  int save_calls = 0;
  int load_calls = 0;
  int last_pos = 0;
  std::vector<int> pos_before_prefill;
  std::vector<float> logits;

  void clear_counters() {
    reset_calls = prefill_calls = prefill_topk_calls = checkpoint_calls = rollback_calls = save_calls = load_calls = 0;
    last_pos = 0;
    pos_before_prefill.clear();
  }
};

FakeModelControl g_ctrl;

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Minimal deterministic stubs for ds41::Model & friends (linked only into this CPU test binary)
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
  if (err) *err = "vision header inspection unavailable in CPU prefix stub";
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
  pos_ += n;
  g_ctrl.last_pos = pos_;
  if (logits_last) std::memcpy(logits_last, g_ctrl.logits.data(), (size_t)cfg_.vocab * sizeof(float));
  return g_ctrl.reply_tok;
}

int32_t Model::prefill_topk(const int32_t*, int n, int k, float, TopKOut& out, const VlSpan*, int) {
  g_ctrl.prefill_topk_calls++;
  g_ctrl.pos_before_prefill.push_back(pos_);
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

namespace {

// Fake state file: 40-byte header (magic, version, pos, seed) + 128-byte payload + 8-byte checksum.
// PrefixCache fingerprints the header and checksum; load_state validates the checksum and restores pos_.
constexpr size_t kFakeStatePayload = 128;
constexpr size_t kFakeStateSize = 40 + kFakeStatePayload + 8;

void put_u64_le(uint8_t* p, uint64_t v) {
  for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}
uint64_t get_u64_le(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
  return v;
}

}  // namespace

bool Model::save_state(const std::string& path) const {
  g_ctrl.save_calls++;
  if (pos_ < 0 || pos_ > g_ctrl.max_pos) return false;
  std::vector<uint8_t> b(kFakeStateSize, 0);
  memcpy(b.data(), "MSTESTS1", 8);
  put_u64_le(b.data() + 8, 1);
  put_u64_le(b.data() + 16, (uint64_t)pos_);
  put_u64_le(b.data() + 24, (uint64_t)g_ctrl.weights_fp);
  put_u64_le(b.data() + 32, (uint64_t)g_ctrl.state_seed);
  for (size_t i = 0; i < kFakeStatePayload; i++) {
    b[40 + i] = (uint8_t)((g_ctrl.state_seed * 17 + (int)i * 13 + pos_ * 7) & 0xff);
  }
  const uint64_t cksum = fnv1a(b.data(), 40 + kFakeStatePayload);
  put_u64_le(b.data() + 40 + kFakeStatePayload, cksum);
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return false;
  f.write((const char*)b.data(), (std::streamsize)b.size());
  return (bool)f;
}

bool Model::load_state(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const std::streampos sz = f.tellg();
  if (sz != (std::streampos)kFakeStateSize) return false;
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> b(kFakeStateSize);
  if (!f.read((char*)b.data(), (std::streamsize)b.size())) return false;
  if (memcmp(b.data(), "MSTESTS1", 8) != 0) return false;
  if (get_u64_le(b.data() + 8) != 1) return false;
  const uint64_t stored = get_u64_le(b.data() + 40 + kFakeStatePayload);
  if (stored != fnv1a(b.data(), 40 + kFakeStatePayload)) return false;
  const uint64_t p = get_u64_le(b.data() + 16);
  if (p > (uint64_t)g_ctrl.max_pos) return false;
  pos_ = (int)p;
  g_ctrl.last_pos = pos_;
  g_ctrl.load_calls++;
  return true;
}

uint64_t Model::weights_fingerprint() const { return g_ctrl.weights_fp; }

const MemStatus& Model::mem_base() const { return p_->mem_base; }
bool Model::mem_pressure() const { return false; }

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

std::string g_temp_root;

void make_root() {
  std::error_code ec;
  std::filesystem::path tmp = std::filesystem::temp_directory_path(ec);
  if (ec) tmp = "/tmp";
  std::string tmpl = (tmp / "macseek_backend_prefix_test_XXXXXX").string();
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char* made = mkdtemp(buf.data());
  if (!made) {
    fprintf(stderr, "mkdtemp failed: %s\n", strerror(errno));
    std::exit(1);
  }
  g_temp_root = made;
}

void cleanup_root() {
  if (!g_temp_root.empty()) std::filesystem::remove_all(g_temp_root);
}

std::string fresh_cache_dir(const char* tag) {
  static int seq = 0;
  std::string dir = g_temp_root + "/" + tag + "_" + std::to_string(seq++);
  std::filesystem::remove_all(dir);
  setenv("MACSEEK_PREFIX_CACHE", "1", 1);
  setenv("MACSEEK_PREFIX_CACHE_DIR", dir.c_str(), 1);
  setenv("MACSEEK_PREFIX_CACHE_MAX_ENTRIES", "4", 1);
  setenv("MACSEEK_PREFIX_CACHE_MAX_MB", "64", 1);
  return dir;
}

int count_snapshot_pairs(const std::string& dir) {
  int state_files = 0, ids_files = 0;
  std::error_code ec;
  for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) break;
    const std::string n = de.path().filename().string();
    if (n.size() >= 6 && n.compare(n.size() - 6, 6, ".state") == 0) state_files++;
    if (n.size() >= 4 && n.compare(n.size() - 4, 4, ".ids") == 0) ids_files++;
  }
  return state_files == ids_files ? state_files : -1;
}

std::string first_ids_path(const std::string& dir) {
  std::error_code ec;
  for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) break;
    const std::string n = de.path().filename().string();
    if (n.size() >= 4 && n.compare(n.size() - 4, 4, ".ids") == 0) return de.path().string();
  }
  return "";
}

void reset_fake_model(uint64_t weights_fp = 0x123456789abcdef0ull, int state_seed = 7) {
  g_ctrl.weights_fp = weights_fp;
  g_ctrl.state_seed = state_seed;
  g_ctrl.clear_counters();
}

void test_save_and_restart_restore(const ms::tok::Tokenizer& tk) {
  const int32_t asst = tk.find_token("<｜Assistant｜>");
  CHECK(asst >= 0);
  const std::string dir = fresh_cache_dir("restart");
  reset_fake_model();
  const std::vector<int32_t> p1 = {0, 10, 11, asst, 20};
  ms::server::GenParams gp;
  gp.max_tokens = 1;
  gp.temperature = 0.0;
  {
    ms::ModelBackend be(tk, "test-model");
    CHECK(be.generate(p1, gp, [](int32_t) { return true; }) == ms::server::Finish::Length);
    CHECK_EQ(get_context_used(be), (long long)p1.size());
    CHECK(g_ctrl.save_calls >= 1);
  }
  CHECK_EQ(count_snapshot_pairs(dir), 1);

  // Simulated restart: a new backend must restore the saved cut-point prefix and not re-prefill it.
  reset_fake_model();
  const std::vector<int32_t> p2 = {0, 10, 11, asst, 30, 31};
  {
    ms::ModelBackend be(tk, "test-model");
    CHECK(be.generate(p2, gp, [](int32_t) { return true; }) == ms::server::Finish::Length);
    CHECK_EQ(be.last_stats().cached_n, 4);  // {0, 10, 11, asst}
    CHECK(g_ctrl.load_calls >= 1);
    CHECK(g_ctrl.rollback_calls == 0);
    CHECK(!g_ctrl.pos_before_prefill.empty());
    if (!g_ctrl.pos_before_prefill.empty()) CHECK_EQ(g_ctrl.pos_before_prefill[0], 4);
    CHECK_EQ(get_context_used(be), (long long)p2.size());
  }
}

void test_image_request_skips_snapshot(const ms::tok::Tokenizer& tk) {
  const int32_t asst = tk.find_token("<｜Assistant｜>");
  CHECK(asst >= 0);
  const std::string dir = fresh_cache_dir("image_skip");
  reset_fake_model();
  const std::vector<int32_t> prompt = {0, 10, 11, 12};
  ms::server::GenParams gp;
  gp.max_tokens = 1;
  gp.temperature = 0.0;
  std::vector<float> embeds((size_t)g_ctrl.dim, 0.25f);
  ms::server::ImageAttachment att;
  att.start = 1;
  att.n_tokens = 1;
  att.embeds = embeds.data();
  att.embeds_len = embeds.size();
  gp.images.push_back(att);
  {
    ms::ModelBackend be(tk, "test-model");
    CHECK(be.generate(prompt, gp, [](int32_t) { return true; }) == ms::server::Finish::Length);
    CHECK(g_ctrl.save_calls == 0);
  }
  CHECK_EQ(count_snapshot_pairs(dir), 0);

  // Same prompt without images saves a text-only snapshot.
  const std::string dir2 = fresh_cache_dir("text_save");
  reset_fake_model();
  ms::server::GenParams text_gp = gp;
  text_gp.images.clear();
  {
    ms::ModelBackend be(tk, "test-model");
    CHECK(be.generate(prompt, text_gp, [](int32_t) { return true; }) == ms::server::Finish::Length);
    CHECK(g_ctrl.save_calls >= 1);
  }
  CHECK_EQ(count_snapshot_pairs(dir2), 1);
}

void test_identity_mismatch_skips_restore(const ms::tok::Tokenizer& tk) {
  const int32_t asst = tk.find_token("<｜Assistant｜>");
  CHECK(asst >= 0);
  const std::string dir = fresh_cache_dir("identity");
  reset_fake_model(0xAAAA0000AAAA0000ull);
  const std::vector<int32_t> p1 = {0, 10, 11, asst, 20};
  ms::server::GenParams gp;
  gp.max_tokens = 1;
  gp.temperature = 0.0;
  {
    ms::ModelBackend be(tk, "test-model");
    CHECK(be.generate(p1, gp, [](int32_t) { return true; }) == ms::server::Finish::Length);
  }
  CHECK_EQ(count_snapshot_pairs(dir), 1);

  reset_fake_model(0xBBBB0000BBBB0000ull);
  const std::vector<int32_t> p2 = {0, 10, 11, asst, 30};
  {
    ms::ModelBackend be(tk, "test-model");
    CHECK_EQ(count_snapshot_pairs(dir), 0);  // old-identity pair cleaned up at init
    CHECK(be.generate(p2, gp, [](int32_t) { return true; }) == ms::server::Finish::Length);
    CHECK_EQ(be.last_stats().cached_n, 0);
    CHECK(g_ctrl.load_calls == 0);
    CHECK(!g_ctrl.pos_before_prefill.empty());
    if (!g_ctrl.pos_before_prefill.empty()) CHECK_EQ(g_ctrl.pos_before_prefill[0], 0);
  }
  CHECK_EQ(count_snapshot_pairs(dir), 1);  // new-identity snapshot saved for p2
}

void test_corrupt_ids_falls_back(const ms::tok::Tokenizer& tk) {
  const int32_t asst = tk.find_token("<｜Assistant｜>");
  CHECK(asst >= 0);
  const std::string dir = fresh_cache_dir("corrupt");
  reset_fake_model();
  const std::vector<int32_t> p1 = {0, 10, 11, asst, 20};
  ms::server::GenParams gp;
  gp.max_tokens = 1;
  gp.temperature = 0.0;
  {
    ms::ModelBackend be(tk, "test-model");
    CHECK(be.generate(p1, gp, [](int32_t) { return true; }) == ms::server::Finish::Length);
  }
  const std::string ids = first_ids_path(dir);
  CHECK(!ids.empty());
  if (!ids.empty()) CHECK(truncate(ids.c_str(), 50) == 0);

  reset_fake_model();
  const std::vector<int32_t> p2 = {0, 10, 11, asst, 30};
  {
    ms::ModelBackend be(tk, "test-model");
    CHECK_EQ(count_snapshot_pairs(dir), 0);  // corrupt pair removed at init
    CHECK(be.generate(p2, gp, [](int32_t) { return true; }) == ms::server::Finish::Length);
    CHECK_EQ(be.last_stats().cached_n, 0);
    CHECK(g_ctrl.load_calls == 0);
  }
  CHECK_EQ(count_snapshot_pairs(dir), 1);
}

}  // namespace

int main() {
  setenv("MACSEEK_PREFIX_CACHE", "0", 1);  // hermetic default; individual tests set a temp dir
  setenv("MACSEEK_SPEC", "0", 1);
  make_root();
  auto tk = make_test_tokenizer();
  if (!tk) {
    cleanup_root();
    return 1;
  }
  test_save_and_restart_restore(*tk);
  test_image_request_skips_snapshot(*tk);
  test_identity_mismatch_skips_restore(*tk);
  test_corrupt_ids_falls_back(*tk);
  cleanup_root();
  fprintf(stderr, "test_model_backend_prefix: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
