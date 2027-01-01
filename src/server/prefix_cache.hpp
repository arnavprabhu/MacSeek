#pragma once
// Disk-backed conversation prefix snapshot cache for `macseek serve` (MACSEEK_PREFIX_CACHE*).
//
// Each snapshot is a pair of files in a private 0700 cache directory:
//   - `<base>.state`: model KV / engram-hasher state written by the caller (`ds41::Model::save_state`)
//   - `<base>.ids`:   checksummed token-ID file with a 72-byte header (magic, version, model identity,
//                     token count, token checksum, and fingerprints of the paired `.state` file)
//
// Snapshot files are created 0600 through `O_NOFOLLOW` file descriptors, written to unique temp names and renamed
// atomically. Cache operations take an advisory `flock` on `<dir>/.lock` so concurrent processes cannot observe
// half-written or mismatched pairs; startup also removes stale temp files and orphaned `.ids`/`.state` files.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace ms::server {

inline constexpr size_t kPrefixIdsHeaderBytes = 72;

struct PrefixCacheOptions {
  bool enabled = true;
  std::string dir;                                        // empty -> $HOME/Library/Caches/MacSeek/prefix
  uint64_t max_bytes = 1024ull << 20;                     // on-disk budget for .state + .ids pairs
  size_t max_entries = 6;                                 // LRU entry cap
  uint64_t identity = 0;                                  // model weights + tokenizer identity fingerprint
  uint64_t max_ids_bytes = 64ull << 20;                   // hard cap checked with fstat() before reading .ids
};

struct PrefixCacheEntry {
  std::string base;
  std::string state_path;
  std::string ids_path;
  std::vector<int32_t> tokens;
  uint64_t bytes = 0;   // .state + .ids bytes
  int64_t stamp = 0;    // last use, nanoseconds since Unix epoch
};

// Mix a model weights/metadata fingerprint and a tokenizer fingerprint into the snapshot identity stored in .ids.
uint64_t prefix_snapshot_identity(uint64_t weights_fingerprint, uint64_t tokenizer_fingerprint);

class PrefixCache {
 public:
  using StateWriter = std::function<bool(const std::string& tmp_state_path)>;
  using RestoreCallback =
      std::function<bool(const std::string& state_path, const std::vector<int32_t>& tokens)>;

  PrefixCache();
  ~PrefixCache();
  PrefixCache(const PrefixCache&) = delete;
  PrefixCache& operator=(const PrefixCache&) = delete;

  // Resolve/create the private cache directory, take the advisory lock, index and clean up existing snapshots.
  // Disables the cache (with a stderr warning) if the directory cannot be made private or HOME is unset with no dir.
  void init(const PrefixCacheOptions& opts);
  bool enabled() const;
  const std::string& dir() const;

  // Longest snapshot whose tokens are a strict prefix of `prompt`; updates `best_len`. Returns index or -1.
  int best(const std::vector<int32_t>& prompt, size_t& best_len) const;

  // Save a text-only snapshot. `has_images` requests are skipped. Returns true if the snapshot was kept after prune.
  bool save(const std::vector<int32_t>& tokens, bool has_images, const StateWriter& write_state);

  // Re-validate the entry files on disk and invoke `restore_state` while holding the cache lock. Touches (LRU)
  // the entry on success; removes the pair on validation or load failure.
  bool restore(int idx, const RestoreCallback& restore_state);

  // Evict least-recently-used entries until the entry and byte budgets are satisfied.
  void prune();

  size_t size() const;
  bool entry(size_t idx, PrefixCacheEntry& out) const;

 private:
  void close_fds();
  void scan_locked();
  void prune_locked();
  void touch_locked(size_t idx);
  void remove_entry_locked(size_t idx);
  void unlink_pair_locked(const std::string& base);
  int64_t next_stamp_locked();
  bool exists_locked(const std::string& name) const;
  std::string full_path(const std::string& name) const;

  mutable std::mutex mu_;
  bool enabled_ = false;
  std::string dir_;
  uint64_t max_bytes_ = 0;
  size_t max_entries_ = 0;
  uint64_t identity_ = 0;
  uint64_t max_ids_bytes_ = 0;
  int dir_fd_ = -1;
  int lock_fd_ = -1;
  int64_t last_stamp_ = 0;
  uint64_t seq_ = 0;
  std::vector<PrefixCacheEntry> entries_;
};

}  // namespace ms::server
