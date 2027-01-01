#include "server/prefix_cache.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <set>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace ms::server {

namespace {

constexpr char kIdsMagic[8] = {'M', 'S', 'P', 'X', 'I', 'D', 'S', '1'};
constexpr uint32_t kIdsVersion = 1;
// 8 magic + 4 version + 4 reserved + 6 * 8 fields + 8 header hash.
constexpr size_t kIdsHeaderBytes = kPrefixIdsHeaderBytes;
constexpr size_t kStateHeadBytes = 40;  // ds41 state header: magic, version, config fp, pos, span count
constexpr size_t kStateTailBytes = 8;   // ds41 state payload checksum trailer
constexpr size_t kMinStateBytes = kStateHeadBytes + kStateTailBytes;

constexpr uint64_t kHashSeed = 14695981039346656037ull;
constexpr uint64_t kHashPrime = 1099511628211ull;

uint64_t hash_update(uint64_t h, const void* data, size_t n) {
  const auto* p = (const uint8_t*)data;
  for (size_t i = 0; i < n; i++) {
    h ^= p[i];
    h *= kHashPrime;
  }
  return h;
}

uint64_t hash_bytes(const void* data, size_t n, uint64_t seed = kHashSeed) {
  return hash_update(seed, data, n);
}

void put_u32(uint8_t* p, uint32_t v) {
  for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}

uint32_t get_u32(const uint8_t* p) {
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) v |= (uint32_t)p[i] << (8 * i);
  return v;
}

void put_u64(uint8_t* p, uint64_t v) {
  for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}

uint64_t get_u64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
  return v;
}

uint64_t hash_u64(uint64_t h, uint64_t v) {
  uint8_t b[8];
  put_u64(b, v);
  return hash_update(h, b, sizeof(b));
}

bool flock_op(int fd, int op) {
  while (flock(fd, op) != 0) {
    if (errno == EINTR) continue;
    return false;
  }
  return true;
}

struct ScopedFlock {
  int fd = -1;
  bool locked = false;
  explicit ScopedFlock(int f) : fd(f) {
    if (fd >= 0 && flock_op(fd, LOCK_EX)) locked = true;
  }
  ~ScopedFlock() {
    if (locked) flock_op(fd, LOCK_UN);
  }
};

bool write_all(int fd, const void* data, size_t n) {
  const auto* p = (const uint8_t*)data;
  while (n > 0) {
    const ssize_t w = write(fd, p, n);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (w == 0) return false;
    p += (size_t)w;
    n -= (size_t)w;
  }
  return true;
}

bool pread_all(int fd, void* dst, size_t n, uint64_t off) {
  auto* p = (uint8_t*)dst;
  while (n > 0) {
    const ssize_t r = pread(fd, p, n, (off_t)off);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    p += (size_t)r;
    n -= (size_t)r;
    off += (uint64_t)r;
  }
  return true;
}

bool ends_with(const std::string& s, const char* suffix) {
  const size_t n = strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

std::string join_path(const std::string& dir, const std::string& name) {
  if (dir.empty()) return name;
  if (dir.back() == '/') return dir + name;
  return dir + "/" + name;
}

int64_t now_ns() {
  return (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

int64_t stat_stamp(const struct stat& st) {
#ifdef __APPLE__
  return (int64_t)st.st_mtimespec.tv_sec * 1000000000ll + (int64_t)st.st_mtimespec.tv_nsec;
#else
  return (int64_t)st.st_mtim.tv_sec * 1000000000ll + (int64_t)st.st_mtim.tv_nsec;
#endif
}

bool set_mtime_ns(int dir_fd, const std::string& name, int64_t stamp) {
  if (stamp < 0) return false;
  struct timespec ts[2];
  ts[0].tv_sec = (time_t)(stamp / 1000000000ll);
  ts[0].tv_nsec = (long)(stamp % 1000000000ll);
  ts[1] = ts[0];
  return utimensat(dir_fd, name.c_str(), ts, 0) == 0;
}

// Create `dir` (and missing parents) with 0700 permissions, rejecting a symlink or non-directory as the final
// cache directory. Existing ancestors may themselves be symlinks (e.g. /var on macOS); only the cache dir is
// required to be a real, private directory.
bool ensure_private_dir(const std::string& dir_in, std::string& err) {
  std::string dir = dir_in;
  while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
  if (dir.empty()) {
    err = "empty cache directory path";
    return false;
  }
  std::string cur;
  size_t i = 0;
  if (dir[0] == '/') {
    cur = "/";
    i = 1;
  }
  while (i <= dir.size()) {
    size_t j = dir.find('/', i);
    const bool last = (j == std::string::npos);
    if (last) j = dir.size();
    const std::string comp = dir.substr(i, j - i);
    i = j + 1;
    if (comp.empty()) {
      if (last) break;
      continue;
    }
    if (!cur.empty() && cur.back() != '/') cur += '/';
    cur += comp;
    struct stat st{};
    if (lstat(cur.c_str(), &st) == 0) {
      if (last) {
        if (S_ISLNK(st.st_mode)) {
          err = "cache directory is a symlink";
          return false;
        }
        if (!S_ISDIR(st.st_mode)) {
          err = "cache path is not a directory";
          return false;
        }
      } else {
        struct stat followed{};
        if (stat(cur.c_str(), &followed) != 0 || !S_ISDIR(followed.st_mode)) {
          err = "parent path is not a directory";
          return false;
        }
      }
    } else if (errno == ENOENT) {
      if (mkdir(cur.c_str(), 0700) != 0) {
        if (errno != EEXIST) {
          err = strerror(errno);
          return false;
        }
        if (last) {
          struct stat again{};
          if (lstat(cur.c_str(), &again) != 0 || !S_ISDIR(again.st_mode) || S_ISLNK(again.st_mode)) {
            err = "cache directory could not be created";
            return false;
          }
        }
      }
    } else {
      err = strerror(errno);
      return false;
    }
    if (last) break;
  }
  if (chmod(dir.c_str(), 0700) != 0) {
    err = strerror(errno);
    return false;
  }
  return true;
}

struct IdsHeader {
  uint64_t identity = 0;
  uint64_t token_count = 0;
  uint64_t tokens_hash = 0;
  uint64_t state_size = 0;
  uint64_t state_head_hash = 0;
  uint64_t state_tail_hash = 0;
};

void pack_header(const IdsHeader& h, uint8_t out[kIdsHeaderBytes]) {
  memcpy(out, kIdsMagic, sizeof(kIdsMagic));
  put_u32(out + 8, kIdsVersion);
  put_u32(out + 12, 0);
  put_u64(out + 16, h.identity);
  put_u64(out + 24, h.token_count);
  put_u64(out + 32, h.tokens_hash);
  put_u64(out + 40, h.state_size);
  put_u64(out + 48, h.state_head_hash);
  put_u64(out + 56, h.state_tail_hash);
  put_u64(out + 64, hash_bytes(out, 64));
}

bool unpack_header(const uint8_t in[kIdsHeaderBytes], IdsHeader& h) {
  if (memcmp(in, kIdsMagic, sizeof(kIdsMagic)) != 0) return false;
  if (get_u32(in + 8) != kIdsVersion) return false;
  if (get_u32(in + 12) != 0) return false;
  if (get_u64(in + 64) != hash_bytes(in, 64)) return false;
  h.identity = get_u64(in + 16);
  h.token_count = get_u64(in + 24);
  h.tokens_hash = get_u64(in + 32);
  h.state_size = get_u64(in + 40);
  h.state_head_hash = get_u64(in + 48);
  h.state_tail_hash = get_u64(in + 56);
  return true;
}

uint64_t tokens_hash_of(const std::vector<int32_t>& toks) {
  uint64_t h = hash_u64(kHashSeed, toks.size());
  for (int32_t t : toks) {
    uint8_t b[4];
    put_u32(b, (uint32_t)t);
    h = hash_update(h, b, sizeof(b));
  }
  return h;
}

// Fingerprint a state file from its size, first 40-byte header, and trailing 8-byte payload checksum. This binds
// a `.ids` token list to the exact `.state` payload without hashing the full (potentially large) state file.
bool state_fingerprint_at(int dir_fd, const std::string& name, uint64_t& size, uint64_t& head_hash,
                          uint64_t& tail_hash) {
  const int fd = openat(dir_fd, name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st{};
  bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= (off_t)kMinStateBytes;
  if (ok) {
    (void)fchmod(fd, 0600);
    const uint64_t sz = (uint64_t)st.st_size;
    uint8_t head[kStateHeadBytes];
    uint8_t tail[kStateTailBytes];
    ok = pread_all(fd, head, sizeof(head), 0) && pread_all(fd, tail, sizeof(tail), sz - sizeof(tail));
    if (ok) {
      size = sz;
      head_hash = hash_bytes(head, sizeof(head), kHashSeed);
      tail_hash = hash_bytes(tail, sizeof(tail), kHashSeed ^ 0x9E3779B97F4A7C15ull);
    }
  }
  close(fd);
  return ok;
}

struct ParsedIds {
  IdsHeader hdr;
  std::vector<int32_t> tokens;
  uint64_t ids_size = 0;
};

bool read_ids_at(int dir_fd, const std::string& name, uint64_t expected_identity, uint64_t max_ids_bytes,
                 ParsedIds& out) {
  if (max_ids_bytes < kIdsHeaderBytes) return false;
  const int fd = openat(dir_fd, name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st{};
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    close(fd);
    return false;
  }
  const uint64_t file_size = st.st_size < 0 ? 0 : (uint64_t)st.st_size;
  // Enforce the hard size bound before reading anything from the .ids file.
  if (file_size < kIdsHeaderBytes || file_size > max_ids_bytes) {
    close(fd);
    return false;
  }
  (void)fchmod(fd, 0600);

  uint8_t hdr_buf[kIdsHeaderBytes];
  IdsHeader hdr;
  if (!pread_all(fd, hdr_buf, sizeof(hdr_buf), 0) || !unpack_header(hdr_buf, hdr) ||
      hdr.identity != expected_identity) {
    close(fd);
    return false;
  }
  if (hdr.token_count > (max_ids_bytes - kIdsHeaderBytes) / 4) {
    close(fd);
    return false;
  }
  const uint64_t body_bytes = hdr.token_count * 4;
  if (body_bytes > max_ids_bytes - kIdsHeaderBytes || kIdsHeaderBytes + body_bytes != file_size) {
    close(fd);
    return false;
  }

  std::vector<int32_t> toks;
  toks.reserve((size_t)hdr.token_count);
  uint64_t h = hash_u64(kHashSeed, hdr.token_count);
  uint64_t remaining = body_bytes;
  uint64_t off = kIdsHeaderBytes;
  uint8_t buf[4096];
  while (remaining > 0) {
    const size_t chunk = (size_t)std::min<uint64_t>(remaining, sizeof(buf));
    if ((chunk % 4) != 0 || !pread_all(fd, buf, chunk, off)) {
      close(fd);
      return false;
    }
    h = hash_update(h, buf, chunk);
    for (size_t i = 0; i < chunk; i += 4) toks.push_back((int32_t)get_u32(buf + i));
    off += chunk;
    remaining -= chunk;
  }
  close(fd);
  if (h != hdr.tokens_hash) return false;
  out.hdr = hdr;
  out.tokens = std::move(toks);
  out.ids_size = file_size;
  return true;
}

bool validate_pair_at(int dir_fd, const std::string& dir, const std::string& base, uint64_t identity,
                      uint64_t max_ids_bytes, PrefixCacheEntry& out) {
  ParsedIds ids;
  if (!read_ids_at(dir_fd, base + ".ids", identity, max_ids_bytes, ids)) return false;
  uint64_t state_size = 0, state_head = 0, state_tail = 0;
  if (!state_fingerprint_at(dir_fd, base + ".state", state_size, state_head, state_tail)) return false;
  if (ids.hdr.state_size != state_size || ids.hdr.state_head_hash != state_head ||
      ids.hdr.state_tail_hash != state_tail) {
    return false;
  }
  const std::string state_name = base + ".state";
  struct stat st{};
  if (fstatat(dir_fd, state_name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode)) return false;
  out.base = base;
  out.state_path = join_path(dir, state_name);
  out.ids_path = join_path(dir, base + ".ids");
  out.tokens = std::move(ids.tokens);
  out.bytes = state_size + ids.ids_size;
  out.stamp = stat_stamp(st);
  return true;
}

}  // namespace

uint64_t prefix_snapshot_identity(uint64_t weights_fingerprint, uint64_t tokenizer_fingerprint) {
  static constexpr char kDomain[] = "macseek-prefix-snapshot-identity-v1";
  uint64_t h = hash_bytes(kDomain, sizeof(kDomain) - 1);
  h = hash_u64(h, weights_fingerprint);
  h = hash_u64(h, tokenizer_fingerprint);
  return h;
}

PrefixCache::PrefixCache() = default;

PrefixCache::~PrefixCache() {
  std::lock_guard<std::mutex> g(mu_);
  close_fds();
}

void PrefixCache::close_fds() {
  if (lock_fd_ >= 0) {
    close(lock_fd_);
    lock_fd_ = -1;
  }
  if (dir_fd_ >= 0) {
    close(dir_fd_);
    dir_fd_ = -1;
  }
}

std::string PrefixCache::full_path(const std::string& name) const { return join_path(dir_, name); }

bool PrefixCache::exists_locked(const std::string& name) const {
  struct stat st{};
  return fstatat(dir_fd_, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0;
}

bool PrefixCache::enabled() const {
  std::lock_guard<std::mutex> g(mu_);
  return enabled_;
}

const std::string& PrefixCache::dir() const { return dir_; }

void PrefixCache::unlink_pair_locked(const std::string& base) {
  if (dir_fd_ < 0) return;
  (void)unlinkat(dir_fd_, (base + ".state").c_str(), 0);
  (void)unlinkat(dir_fd_, (base + ".ids").c_str(), 0);
}

void PrefixCache::remove_entry_locked(size_t idx) {
  if (idx >= entries_.size()) return;
  unlink_pair_locked(entries_[idx].base);
  entries_.erase(entries_.begin() + (ptrdiff_t)idx);
}

void PrefixCache::init(const PrefixCacheOptions& opts) {
  std::lock_guard<std::mutex> g(mu_);
  close_fds();
  enabled_ = false;
  dir_.clear();
  entries_.clear();
  max_bytes_ = std::max<uint64_t>(1, opts.max_bytes);
  max_entries_ = std::max<size_t>(1, opts.max_entries);
  identity_ = opts.identity;
  max_ids_bytes_ = opts.max_ids_bytes;
  last_stamp_ = 0;
  seq_ = 0;
  if (!opts.enabled) return;
  if (max_ids_bytes_ < kIdsHeaderBytes) max_ids_bytes_ = kIdsHeaderBytes;

  std::string dir = opts.dir;
  if (dir.empty()) {
    const char* home = getenv("HOME");
    if (!home || !*home) {
      fprintf(stderr,
              "serve: prefix cache disabled (HOME is not set and MACSEEK_PREFIX_CACHE_DIR is empty)\n");
      return;
    }
    dir = std::string(home) + "/Library/Caches/MacSeek/prefix";
  }
  std::string err;
  if (!ensure_private_dir(dir, err)) {
    fprintf(stderr, "serve: prefix cache disabled (%s: %s)\n", dir.c_str(), err.c_str());
    return;
  }
  const int dfd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (dfd < 0) {
    fprintf(stderr, "serve: prefix cache disabled (%s: %s)\n", dir.c_str(), strerror(errno));
    return;
  }
  dir_fd_ = dfd;
  const int lfd = openat(dir_fd_, ".lock", O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (lfd < 0) {
    fprintf(stderr, "serve: prefix cache disabled (%s: %s)\n", dir.c_str(), strerror(errno));
    close_fds();
    return;
  }
  struct stat lst{};
  if (fstat(lfd, &lst) != 0 || !S_ISREG(lst.st_mode)) {
    fprintf(stderr, "serve: prefix cache disabled (%s: invalid lock file)\n", dir.c_str());
    close(lfd);
    close_fds();
    return;
  }
  (void)fchmod(lfd, 0600);
  lock_fd_ = lfd;
  dir_ = dir;
  enabled_ = true;
  ScopedFlock lock(lock_fd_);
  if (!lock.locked) {
    fprintf(stderr, "serve: prefix cache disabled (%s: unable to lock)\n", dir.c_str());
    enabled_ = false;
    close_fds();
    return;
  }
  scan_locked();
  prune_locked();
  if (!entries_.empty())
    fprintf(stderr, "serve: prefix cache: %zu snapshot(s) loaded from %s\n", entries_.size(), dir_.c_str());
}

void PrefixCache::scan_locked() {
  entries_.clear();
  last_stamp_ = 0;
  const int dup_fd = dup(dir_fd_);
  if (dup_fd < 0) return;
  DIR* d = fdopendir(dup_fd);
  if (!d) {
    close(dup_fd);
    return;
  }
  std::vector<std::string> names;
  while (dirent* ent = readdir(d)) {
    if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
    names.emplace_back(ent->d_name);
  }
  closedir(d);
  std::sort(names.begin(), names.end());

  std::set<std::string> bases;
  for (const std::string& name : names) {
    if (name == ".lock") continue;
    struct stat st{};
    if (fstatat(dir_fd_, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
      (void)unlinkat(dir_fd_, name.c_str(), 0);
      continue;
    }
    if (!S_ISREG(st.st_mode)) {
      // Refuse symlinks, sockets, fifos, directories with snapshot-like names.
      (void)unlinkat(dir_fd_, name.c_str(), 0);
      continue;
    }
    if (ends_with(name, ".tmp") || ends_with(name, ".part")) {
      (void)unlinkat(dir_fd_, name.c_str(), 0);
      continue;
    }
    if (ends_with(name, ".state")) {
      bases.insert(name.substr(0, name.size() - 6));
    } else if (ends_with(name, ".ids")) {
      bases.insert(name.substr(0, name.size() - 4));
    }
  }
  for (const std::string& base : bases) {
    PrefixCacheEntry e;
    if (!validate_pair_at(dir_fd_, dir_, base, identity_, max_ids_bytes_, e)) {
      unlink_pair_locked(base);
      continue;
    }
    if (e.stamp > last_stamp_) last_stamp_ = e.stamp;
    entries_.push_back(std::move(e));
  }
  std::sort(entries_.begin(), entries_.end(), [](const PrefixCacheEntry& a, const PrefixCacheEntry& b) {
    if (a.stamp != b.stamp) return a.stamp > b.stamp;
    return a.base < b.base;
  });
}

void PrefixCache::prune_locked() {
  for (;;) {
    uint64_t total = 0;
    for (const auto& e : entries_) total += e.bytes;
    if (entries_.empty()) break;
    if (entries_.size() <= max_entries_ && total <= max_bytes_) break;
    size_t victim = 0;
    for (size_t i = 1; i < entries_.size(); i++) {
      if (entries_[i].stamp < entries_[victim].stamp ||
          (entries_[i].stamp == entries_[victim].stamp && entries_[i].base < entries_[victim].base)) {
        victim = i;
      }
    }
    remove_entry_locked(victim);
  }
}

int64_t PrefixCache::next_stamp_locked() {
  int64_t max_stamp = last_stamp_;
  for (const auto& e : entries_) max_stamp = std::max(max_stamp, e.stamp);
  if (max_stamp == std::numeric_limits<int64_t>::max()) max_stamp = std::numeric_limits<int64_t>::max() - 1;
  const int64_t s = std::max(now_ns(), max_stamp + 1);
  last_stamp_ = s;
  return s;
}

void PrefixCache::touch_locked(size_t idx) {
  if (idx >= entries_.size() || dir_fd_ < 0) return;
  PrefixCacheEntry& e = entries_[idx];
  e.stamp = next_stamp_locked();
  set_mtime_ns(dir_fd_, e.base + ".state", e.stamp);
}

int PrefixCache::best(const std::vector<int32_t>& prompt, size_t& best_len) const {
  std::lock_guard<std::mutex> g(mu_);
  best_len = 0;
  int best_idx = -1;
  if (!enabled_) return -1;
  for (size_t i = 0; i < entries_.size(); i++) {
    const auto& t = entries_[i].tokens;
    if (t.size() <= best_len || t.size() >= prompt.size()) continue;
    if (std::equal(t.begin(), t.end(), prompt.begin())) {
      best_idx = (int)i;
      best_len = t.size();
    }
  }
  return best_idx;
}

bool PrefixCache::save(const std::vector<int32_t>& tokens, bool has_images, const StateWriter& write_state) {
  if (has_images || tokens.empty() || !write_state) return false;
  std::lock_guard<std::mutex> g(mu_);
  if (!enabled_ || dir_fd_ < 0 || lock_fd_ < 0) return false;
  ScopedFlock lock(lock_fd_);
  if (!lock.locked) return false;
  if (max_ids_bytes_ < kIdsHeaderBytes ||
      tokens.size() > (max_ids_bytes_ - kIdsHeaderBytes) / sizeof(int32_t)) {
    return false;
  }
  for (const auto& e : entries_) {
    if (e.tokens == tokens) return false;
  }

  const uint64_t tokens_hash = tokens_hash_of(tokens);
  const uint64_t ids_size = kIdsHeaderBytes + tokens.size() * sizeof(int32_t);
  const int64_t ns = now_ns();

  std::string base;
  std::string tmp_state_name;
  std::string tmp_ids_name;
  int state_fd = -1;
  for (int attempt = 0; attempt < 64; attempt++) {
    char buf[192];
    snprintf(buf, sizeof(buf), "snap_%lld_%zu_%016llx_%ld_%llu", (long long)ns, tokens.size(),
             (unsigned long long)tokens_hash, (long)getpid(), (unsigned long long)(seq_++));
    base = buf;
    tmp_state_name = base + ".state.tmp";
    tmp_ids_name = base + ".ids.tmp";
    state_fd = openat(dir_fd_, tmp_state_name.c_str(),
                      O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (state_fd >= 0) break;
    if (errno != EEXIST) {
      fprintf(stderr, "serve: prefix cache: create temp state failed (%s: %s)\n", dir_.c_str(), strerror(errno));
      return false;
    }
  }
  if (state_fd < 0) return false;
  close(state_fd);
  state_fd = -1;

  auto cleanup_temps = [&]() {
    (void)unlinkat(dir_fd_, tmp_state_name.c_str(), 0);
    (void)unlinkat(dir_fd_, tmp_ids_name.c_str(), 0);
  };

  // The caller writes the state file into the pre-created 0600 temp path; then fingerprint it and verify it is a
  // regular, non-symlink file.
  if (!write_state(full_path(tmp_state_name))) {
    cleanup_temps();
    return false;
  }
  uint64_t state_size = 0, state_head = 0, state_tail = 0;
  if (!state_fingerprint_at(dir_fd_, tmp_state_name, state_size, state_head, state_tail)) {
    cleanup_temps();
    fprintf(stderr, "serve: prefix cache: invalid state file for %s\n", base.c_str());
    return false;
  }

  IdsHeader hdr;
  hdr.identity = identity_;
  hdr.token_count = tokens.size();
  hdr.tokens_hash = tokens_hash;
  hdr.state_size = state_size;
  hdr.state_head_hash = state_head;
  hdr.state_tail_hash = state_tail;
  uint8_t hdr_buf[kIdsHeaderBytes];
  pack_header(hdr, hdr_buf);

  const int ids_fd = openat(dir_fd_, tmp_ids_name.c_str(),
                           O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (ids_fd < 0) {
    cleanup_temps();
    return false;
  }
  bool ids_ok = write_all(ids_fd, hdr_buf, sizeof(hdr_buf));
  uint8_t tok_buf[4096];
  size_t tok_off = 0;
  for (size_t i = 0; ids_ok && i < tokens.size(); i++) {
    put_u32(tok_buf + tok_off, (uint32_t)tokens[i]);
    tok_off += 4;
    if (tok_off == sizeof(tok_buf)) {
      ids_ok = write_all(ids_fd, tok_buf, tok_off);
      tok_off = 0;
    }
  }
  if (ids_ok && tok_off > 0) ids_ok = write_all(ids_fd, tok_buf, tok_off);
  if (ids_ok) (void)fsync(ids_fd);
  if (ids_ok) (void)fchmod(ids_fd, 0600);
  close(ids_fd);
  if (!ids_ok) {
    cleanup_temps();
    return false;
  }

  const std::string final_state = base + ".state";
  const std::string final_ids = base + ".ids";
  if (exists_locked(final_state) || exists_locked(final_ids)) {
    cleanup_temps();
    return false;
  }
  const int64_t stamp = next_stamp_locked();
  set_mtime_ns(dir_fd_, tmp_state_name, stamp);
  if (renameat(dir_fd_, tmp_state_name.c_str(), dir_fd_, final_state.c_str()) != 0) {
    cleanup_temps();
    fprintf(stderr, "serve: prefix cache: rename state failed (%s: %s)\n", base.c_str(), strerror(errno));
    return false;
  }
  if (renameat(dir_fd_, tmp_ids_name.c_str(), dir_fd_, final_ids.c_str()) != 0) {
    (void)unlinkat(dir_fd_, final_state.c_str(), 0);
    cleanup_temps();
    fprintf(stderr, "serve: prefix cache: rename ids failed (%s: %s)\n", base.c_str(), strerror(errno));
    return false;
  }
  (void)fsync(dir_fd_);

  PrefixCacheEntry e;
  e.base = base;
  e.state_path = full_path(final_state);
  e.ids_path = full_path(final_ids);
  e.tokens = tokens;
  e.bytes = state_size + ids_size;
  e.stamp = stamp;
  entries_.insert(entries_.begin(), std::move(e));
  prune_locked();

  bool kept = false;
  for (const auto& x : entries_) {
    if (x.base == base) {
      kept = true;
      break;
    }
  }
  if (kept) {
    fprintf(stderr, "serve: prefix cache: saved %zu tokens (%.1f MB)\n", tokens.size(),
            (double)(state_size + ids_size) / 1048576.0);
  }
  return kept;
}

bool PrefixCache::restore(int idx, const RestoreCallback& restore_state) {
  if (!restore_state) return false;
  std::lock_guard<std::mutex> g(mu_);
  if (!enabled_ || dir_fd_ < 0 || lock_fd_ < 0 || idx < 0 || (size_t)idx >= entries_.size()) return false;
  ScopedFlock lock(lock_fd_);
  if (!lock.locked) return false;
  const size_t i = (size_t)idx;
  PrefixCacheEntry fresh;
  if (!validate_pair_at(dir_fd_, dir_, entries_[i].base, identity_, max_ids_bytes_, fresh) ||
      fresh.tokens != entries_[i].tokens) {
    remove_entry_locked(i);
    return false;
  }
  if (!restore_state(fresh.state_path, fresh.tokens)) {
    remove_entry_locked(i);
    return false;
  }
  entries_[i].state_path = std::move(fresh.state_path);
  entries_[i].ids_path = std::move(fresh.ids_path);
  entries_[i].bytes = fresh.bytes;
  touch_locked(i);
  fprintf(stderr, "serve: prefix cache: restored %zu tokens from %s\n", entries_[i].tokens.size(),
          entries_[i].base.c_str());
  return true;
}

void PrefixCache::prune() {
  std::lock_guard<std::mutex> g(mu_);
  if (!enabled_ || dir_fd_ < 0 || lock_fd_ < 0) return;
  ScopedFlock lock(lock_fd_);
  if (lock.locked) prune_locked();
}

size_t PrefixCache::size() const {
  std::lock_guard<std::mutex> g(mu_);
  return entries_.size();
}

bool PrefixCache::entry(size_t idx, PrefixCacheEntry& out) const {
  std::lock_guard<std::mutex> g(mu_);
  if (idx >= entries_.size()) return false;
  out = entries_[idx];
  return true;
}

}  // namespace ms::server
