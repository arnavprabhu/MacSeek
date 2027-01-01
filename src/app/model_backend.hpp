#pragma once
// Model-backed generation for `macseek serve`: prefix reuse of the sequence state, CPU sampling with the common
// OpenAI / llama.cpp parameters, live status for GET /v1/stats.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "model/ds41.hpp"
#include "model/spec_drafter.hpp"
#include "sample/sampling.hpp"
#include "server/http.hpp"
#include "tok/tokenizer.hpp"

namespace ms {

class ModelBackend : public server::Backend {
 public:
  ModelBackend(const tok::Tokenizer& t, std::string id);
  std::string model_id() const override { return id_; }
  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override;
  bool prepare_images(const std::vector<json::Value>& image_blocks,
                      const std::vector<int32_t>& raw_ids,
                      std::vector<int32_t>& expanded_ids,
                      std::vector<server::ImageAttachment>& out_atts,
                      std::string* err,
                      int* http_status = nullptr) override;
  bool inspect_image_header(const uint8_t* bytes, size_t len, int& width, int& height,
                            std::string* err, int* http_status = nullptr) const override;
  bool count_image_tokens(int width, int height, int& out_tokens,
                          std::string* err, int* http_status = nullptr) const override;
  server::GenStats last_stats() const override;
  server::GenError last_error() const override;
  std::string status_json() const override;
  json::Value props_extra() const override;
  int max_context() const override { return max_ctx_; }
  server::BackendCapabilities capabilities() const override;

 private:
  void reset_kv_state();
  // ---- Disk-backed conversation prefix snapshots (MACSEEK_PREFIX_CACHE*) ----
  struct PrefixEntry {
    std::string state_path;
    std::string ids_path;
    std::vector<int32_t> tokens;
    uint64_t bytes = 0;
    int64_t stamp = 0;  // last use, file-clock seconds
  };
  bool prefix_enabled_ = false;
  std::string prefix_dir_;
  uint64_t prefix_max_bytes_ = 0;
  size_t prefix_max_entries_ = 0;
  std::vector<PrefixEntry> prefix_entries_;
  void prefix_init();
  int prefix_best(const std::vector<int32_t>& prompt, size_t& best_len) const;
  bool prefix_restore(int idx);
  void prefix_save(const std::vector<int32_t>& tokens, bool has_images);
  void prefix_prune();
  void prefix_touch(int idx);

  const tok::Tokenizer& tok_;
  std::string id_;
  std::unique_ptr<ds41::Model> m_;
  std::unique_ptr<ds41::SpecDrafter> drafter_;
  int spec_k_ = 0;
  int max_ctx_ = 0;
  struct ImgMeta {
    int start = 0;
    int n_tokens = 0;
    uint64_t lo = 0, hi = 0;
  };
  std::vector<int32_t> hist_;                // tokens in the live sequence state
  std::atomic<size_t> context_used_{0};      // mirrors hist_.size() for lock-free status_json() reads
  std::vector<ImgMeta> hist_imgs_;
  std::shared_ptr<ds41::RollbackCheckpoint> ckpt_;  // O(1) rollback checkpoint at the last prompt's cut point
  std::vector<int32_t> ckpt_toks_;
  std::vector<ImgMeta> ckpt_imgs_;
  std::vector<int32_t> eog_;
  int32_t assistant_id_ = -1;
  std::mt19937_64 rng_{0x9E3779B97F4A7C15ull};
  sample::CpuSampler sampler_;

  mutable std::mutex smu_;
  server::GenStats last_;
  server::GenError last_err_;
  std::string phase_ = "idle";               // idle | vision_encoding | prefill | decode
  int pf_done_ = 0, pf_total_ = 0, pf_base_offset_ = 0, gen_n_ = 0;
  double gen_ms_ = 0;
  long long requests_ = 0;
  bool spec_active_ = false;
  int spec_steps_ = 0;
  long drafts_acc_ = 0, drafts_prop_ = 0;
  int vision_inflight_ = 0;
  int vision_last_images_ = 0;
  int vision_last_tokens_ = 0;
  double vision_last_encode_ms_ = 0.0;
  long long vision_total_images_ = 0;
  double vision_total_encode_ms_ = 0.0;

  // Guarded separately from smu_ so /v1/stats mem_status() syscalls never stall decode steps.
  mutable std::mutex mem_mu_;
  mutable std::chrono::steady_clock::time_point mem_cached_at_{};
  mutable bool mem_cached_valid_ = false;
  mutable MemStatus mem_cached_{};
};

}  // namespace ms
