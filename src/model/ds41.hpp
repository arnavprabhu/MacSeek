#pragma once
// DeepSeek-V4.1-Flash forward pass (SPEC.md §3) on top of the module kernels.
// Decode: one command buffer per layer boundary (router -> CPU -> expert cache -> MoE), see docs/integration.md.
// Prefill: chunks of <= max_chunk tokens; MoE experts processed in groups that fit the expert cache.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "core/metal.hpp"
#include "kernels/quant_types.hpp"
#include "model/config.hpp"
#include "model/engram_hash.hpp"
#include "model/telemetry.hpp"
#include "model/vision.hpp"

namespace ms {
class Gguf; class Weights; class TokenEmbd; class ExpertCache; class EngramFetcher;
namespace attn { struct State; }
}

namespace ms::ds41 {

struct ModelOptions {
  std::string model_path;      // any split; "" = Gguf::default_model_path()
  std::string mmproj_path;     // optional vision projector GGUF; "" = auto-discover mmproj*.gguf next to model_path
  std::string engram_path;     // optional standalone Engram GGUF; "" = auto-discover *Engram*.gguf if absent from model
  double arena_gb = 0;         // expert arena; 0 = auto (device-aware memguard + Metal working set). env MACSEEK_ARENA_GB
  int max_chunk = 4096;        // prefill chunk (<= attn max_chunk)
  int max_logits_rows = 1024;  // rows of full logits a prefill call may return
  bool actq_out = false;       // fp8 sim of the attention output before wo_a (reference act_quant). env MACSEEK_ACTQ_OUT
  int moe_group = 64;          // prefill: experts per MoE group (must fit the cache comfortably). env MACSEEK_MOE_GROUP
  bool verbose = true;
  static ModelOptions from_env();
};

struct DecodeProfile {         // accumulated over decode steps (CPU wall times, ms; gpu_ms = sum of command-buffer GPU time)
  int tokens = 0;
  double total_ms = 0, gpu_wait_ms = 0, expert_ms = 0, encode_ms = 0, engram_ms = 0, gpu_ms = 0, io_stall_ms = 0;
  uint64_t io_bytes = 0;
  void reset() { *this = DecodeProfile{}; }
};
struct PrefillProfile {        // accumulated over prefill chunks
  int chunks = 0; long tokens = 0;
  double total_ms = 0, engram_ms = 0, main_gpu_ms = 0, main_wait_ms = 0, moe_ms = 0, moe_gpu_ms = 0, route_ms = 0;
  uint64_t io_bytes = 0; long experts_used = 0, groups = 0;
  void reset() { *this = PrefillProfile{}; }
  std::string str() const;
};

// In-memory copy of the sequence state (attention caches, compressor state, engram hasher, position): a server
// keeps one per conversation prefix to skip re-prefilling it.
struct MemState {
  int pos = 0;
  std::vector<char> hasher;
  std::vector<std::vector<char>> spans;
  size_t bytes() const { size_t b = hasher.size(); for (auto& s : spans) b += s.size(); return b; }
};

// Lightweight O(1) rollback checkpoint for an active conversation cut point: snapshots only the rolling window
// rings win[0..39] (5.00 MiB), compressor partial states cst[0..3] (28 KiB), EngramHasher::State, position, and
// kv_epoch_. Append-only ckv[0..3] and ikey[0..3] rows remain in place; rollback validates epoch == kv_epoch_ and
// pos_ >= pos, increments kv_epoch_ (invalidating checkpoints from discarded branches), and updates ckpt.epoch to
// the new kv_epoch_ so repeated rollbacks to the same cut point stay valid.
struct RollbackCheckpoint {
  int pos = 0;
  uint64_t epoch = 0;
  std::vector<char> hasher;
  std::vector<char> win;  // concatenated win[0..39] (5,242,880 B)
  std::vector<char> cst;  // concatenated cst[0..3] (28,672 B)
  size_t bytes() const { return hasher.size() + win.size() + cst.size(); }
};

// GPU top-k sampling result (avoids copying 517 KB of logits and sorting 129K floats on CPU in serve mode).
struct TopKOut {
  float vals[64] = {};
  uint32_t ids[64] = {};
  float lse = 0.f;
  int k = 0;
};

// Image-span embedding override inside a prefill token array [0..n): positions [start .. start+len) carry
// kImageTokenId (129264) in `toks` and take `embeds` ([len * model_dim] F32), engram kDead/gate=0, and bias_vl routing.
struct VlSpan {
  int start = 0;
  int len = 0;
  const float* embeds = nullptr;
  size_t embeds_len = 0;  // valid float count at `embeds` (must cover (size_t)len * model_dim)
};

// Verify that every VlSpan has non-null embeddings and sufficient `embeds_len` for `model_dim` before copying.
bool validate_vl_spans(const VlSpan* vl_spans, int n_vl_spans, int chunk_offset, int chunk_n, int model_dim,
                       std::string* err = nullptr);

// Verify that every required and present optional GGUF tensor uses a quantization supported by its runtime kernel
// before allocating GPU memory or loading dense weights. If `per_layer_token_embd.weight` is not in `g`, checks
// `engram_g` when non-null. Returns true if valid; on false writes a diagnostic into `*err` (if non-null).
bool validate_gguf_types(const Gguf& g, int n_layers, std::string* err = nullptr, const Gguf* engram_g = nullptr);

class Model {
 public:
  explicit Model(const ModelOptions& o = ModelOptions::from_env());
  ~Model();
  const Config& config() const { return cfg_; }
  const VisionEncoder* vision() const { return vision_.get(); }
  VisionEncoder* vision() { return vision_.get(); }
  int pos() const { return pos_; }
  void reset();

  // Append n tokens. logits_all: [n][vocab] F32 for every position (n <= max_logits_rows) or nullptr.
  // logits_last: [vocab] for the last position or nullptr. Returns the greedy (temperature 0) or Gumbel-sampled
  // next token after the last position.
  int32_t prefill(const int32_t* toks, int n, float* logits_all = nullptr, float* logits_last = nullptr,
                  const VlSpan* vl_spans = nullptr, int n_vl_spans = 0,
                  float temperature = 0.f, uint64_t seed = 0);
  // Same, but runs GPU top-k (k <= 64) + exact full-vocab logsumexp on the last position instead of copying logits.
  int32_t prefill_topk(const int32_t* toks, int n, int k, float temperature, TopKOut& out,
                       const VlSpan* vl_spans = nullptr, int n_vl_spans = 0);
  // Append one token; returns the greedy (temperature 0) or sampled next token. logits: [vocab] or nullptr.
  int32_t decode(int32_t tok, float* logits = nullptr, float temperature = 0.f, uint64_t seed = 0);
  // Same, returning GPU top-k (k <= 64) + exact full-vocab logsumexp (516 B copy vs 517 KB).
  int32_t decode_topk(int32_t tok, int k, float temperature, TopKOut& out);
  // Bit-exact speculative verification of n tokens (1 <= n <= 8) starting at pos().
  // toks[0] is the current known input token; toks[1..n-1] are n-1 draft tokens.
  // Writes exact greedy next tokens to out_toks[0..n-1] (and optional top1-top2 chunk margins to out_margins[0..n-1]),
  // commits only keep (1..n) accepted tokens with < 3 us CPU rollback of KV/compressor/engram state, advances
  // pos_ += keep, and returns keep.
  int verify_step(const int32_t* toks, int n, int32_t* out_toks, float* out_margins = nullptr,
                  const float* draft_reach = nullptr);
  // Pre-allocate verify_step scratch and compile verify Metal PSOs up to max_k (0 state mutation, avoids cold PSO stall).
  void warmup_verify(int max_k = 8);
  // Top1 - second-chunk-max logit margin from the most recent decode() call (0-cost read from argmax sample_part).
  float last_margin() const { return last_margin_; }
  // Read-only view of the completed last-position logits ([config().vocab] F32) in unified memory after
  // prefill* / decode*, valid until the next forward call.
  const float* last_logits() const;

  bool save_state(const std::string& path) const;
  bool load_state(const std::string& path);
  // Identity fingerprint of the loaded weights/metadata file set: model config fingerprint plus each model and
  // external Engram GGUF split's resolved path, size, and mtime. Binds persisted prefix snapshots to the files.
  uint64_t weights_fingerprint() const;
  std::shared_ptr<MemState> snapshot() const;
  bool restore(const MemState& s);
  std::shared_ptr<RollbackCheckpoint> checkpoint() const;
  bool rollback(RollbackCheckpoint& ckpt);
  uint64_t kv_epoch() const { return kv_epoch_; }
  int max_pos() const;
  // called after each prefill chunk with (tokens done, tokens total) of the current prefill() call
  void set_progress(std::function<void(int, int)> f) { progress_ = std::move(f); }

  DecodeProfile& profile() { return prof_; }
  PrefillProfile& prefill_profile() { return pprof_; }
  std::string stats_report() const;
  ExpertCache& experts() { return *cache_; }

  // Read-only telemetry accessors (no mutation of inference state).
  const EngramFetcher* engram() const { return ef_.get(); }
  bool engram_external() const { return engram_g_ != nullptr; }
  const std::string& engram_filename() const { return engram_filename_; }
  const Weights* weights() const { return w_.get(); }
  const TokenEmbd* token_embd() const { return te_.get(); }
  const QuantProfile& quant_profile() const { return quant_profile_; }
  const MemStatus& mem_base() const;
  bool mem_pressure() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
  Config cfg_;
  ModelOptions o_;
  int pos_ = 0;
  uint64_t kv_epoch_ = 0;
  float last_margin_ = 0.f;
  DecodeProfile prof_;
  PrefillProfile pprof_;
  const int32_t* next_toks_ = nullptr;   // prefill: the next chunk (engram row prefetch)
  int next_n_ = 0;
  long pinned_ = 0;
  std::function<void(int, int)> progress_;   // experts pinned by a multi-chunk prefill (released at the next decode)
  int32_t prefill_chunks(const int32_t* toks, int n, float* logits_all, float* logits_last,
                         float temperature, uint64_t seed, TopKOut* topk_out, int topk_k,
                         const VlSpan* vl_spans, int n_vl_spans);
  int32_t forward(const int32_t* toks, int n, float* logits_all, float* logits_last, float temperature, uint64_t seed,
                  TopKOut* topk_out = nullptr, int topk_k = 0,
                  const VlSpan* vl_spans = nullptr, int n_vl_spans = 0, int chunk_offset = 0);
  std::unique_ptr<Gguf> g_;
  std::unique_ptr<Gguf> engram_g_;  // optional external Engram GGUF (must outlive ef_)
  std::string engram_filename_;
  QuantProfile quant_profile_;
  std::unique_ptr<Weights> w_;
  std::unique_ptr<TokenEmbd> te_;
  std::unique_ptr<ExpertCache> cache_;
  std::unique_ptr<EngramFetcher> ef_;
  std::unique_ptr<EngramHashParams> ehp_;
  std::unique_ptr<EngramHasher> hasher_;
  std::unique_ptr<VisionEncoder> vision_;
};

// Convert a [128, 512] indexer.attn_k tensor from Q8_0 / F16 / F32 / BF16 into raw BF16 [128][512] for attn_kv.metal.
void normalize_idx_k_bf16(q::QType src_type, const void* src_bytes, uint16_t* dst_bf16);

// Versioned state file and in-memory snapshot I/O helpers (used by Model and unit tests).
constexpr uint64_t kStateMagic = 0x3134534b5345534dull;  // "MSESKS41"
constexpr uint64_t kStateVersionV2 = 2;
constexpr uint64_t kStateVersion = 3;
constexpr size_t kHasherStateBytes = 20;  // packed int32_t hist[3] + int64_t pos (no struct padding)

uint64_t state_config_fingerprint(const Config& cfg);
void pack_hasher_state(const EngramHasher::State& hs, uint8_t out[kHasherStateBytes]);
EngramHasher::State unpack_hasher_state(const uint8_t in[kHasherStateBytes]);

bool save_state_file(const std::string& path, const Config& cfg, const attn::State& ast,
                     const EngramHasher::State& hs, int pos);
bool load_state_file(const std::string& path, const Config& cfg, attn::State& ast,
                     EngramHasher::State& hs, int& pos,
                     const std::function<void()>& before_mutate = {},
                     const std::function<void()>& on_mid_load_error = {});
std::shared_ptr<MemState> snapshot_state(const attn::State& ast, const EngramHasher::State& hs, int pos);
bool restore_state(const MemState& st, attn::State& ast, EngramHasher::State& hs, int& pos,
                   const std::function<void()>& before_mutate = {});
std::shared_ptr<RollbackCheckpoint> checkpoint_state(const attn::State& ast, const EngramHasher::State& hs, int pos,
                                                     uint64_t kv_epoch);
bool rollback_state(RollbackCheckpoint& ckpt, attn::State& ast, EngramHasher::State& hs, int& pos, uint64_t& kv_epoch,
                    const std::function<void()>& before_mutate = {});

}  // namespace ms::ds41
