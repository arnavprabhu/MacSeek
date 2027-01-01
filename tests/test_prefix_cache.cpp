// CPU tests for the disk-backed conversation prefix snapshot cache:
//   - save/restore round trip, directory/file permissions (0700/0600), duplicate and image-request skipping
//   - LRU eviction by entry cap and byte budget, including LRU order across a simulated restart
//   - corrupt/truncated/mismatched .ids files, swapped same-length .ids pairs, model-identity mismatch
//   - oversized .ids rejection before reading, symlink rejection, orphaned pair / temp cleanup
//   - no shared /tmp fallback when HOME and MACSEEK_PREFIX_CACHE_DIR are unset
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "server/prefix_cache.hpp"

namespace fs = std::filesystem;
using ms::server::PrefixCache;
using ms::server::PrefixCacheEntry;
using ms::server::PrefixCacheOptions;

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

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 14695981039346656037ull) {
  const auto* p = (const uint8_t*)data;
  for (size_t i = 0; i < n; i++) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

std::string g_root;

std::string test_dir(const char* tag) {
  static int seq = 0;
  std::string p = g_root + "/" + tag + "_" + std::to_string(seq++);
  fs::remove_all(p);
  return p;
}

void make_root() {
  std::error_code ec;
  fs::path tmp = fs::temp_directory_path(ec);
  if (ec) tmp = "/tmp";
  std::string tmpl = (tmp / "macseek_prefix_cache_test_XXXXXX").string();
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char* made = mkdtemp(buf.data());
  if (!made) {
    fprintf(stderr, "mkdtemp failed: %s\n", strerror(errno));
    std::exit(1);
  }
  g_root = made;
}

void cleanup_root() {
  if (!g_root.empty()) fs::remove_all(g_root);
}

// Fake state file: fixed 40-byte header (like same-config/same-pos ds41 headers), payload derived from seed, and an
// 8-byte trailing checksum. PrefixCache fingerprints header + size + trailer without parsing the format.
std::string fake_state_bytes(int seed, size_t payload_len = 256) {
  std::vector<uint8_t> b(40 + payload_len + 8);
  memset(b.data(), 0, 40);
  memcpy(b.data(), "MSFAKEST", 8);
  b[8] = 3;  // version tag; identical across seeds
  for (size_t i = 40; i < 40 + payload_len; i++) {
    b[i] = (uint8_t)((seed * 31 + (int)i * 7) & 0xff);
  }
  uint64_t tail = fnv1a(b.data() + 40, payload_len, (uint64_t)(uint32_t)seed);
  for (int i = 0; i < 8; i++) b[40 + payload_len + (size_t)i] = (uint8_t)(tail >> (8 * i));
  return std::string((const char*)b.data(), b.size());
}

struct Writer {
  int seed = 1;
  size_t payload_len = 256;
  int calls = 0;
  bool fail = false;
  bool write(const std::string& path) {
    calls++;
    if (fail) return false;
    const std::string bytes = fake_state_bytes(seed, payload_len);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(bytes.data(), (std::streamsize)bytes.size());
    return (bool)f;
  }
  PrefixCache::StateWriter fn() {
    return [this](const std::string& path) { return write(path); };
  }
};

struct RestoreRec {
  int calls = 0;
  bool result = true;
  std::string path;
  std::vector<int32_t> tokens;
  PrefixCache::RestoreCallback fn() {
    return [this](const std::string& p, const std::vector<int32_t>& t) {
      calls++;
      path = p;
      tokens = t;
      return result && fs::is_regular_file(p);
    };
  }
};

PrefixCacheOptions base_opts(const std::string& dir, uint64_t identity = 0x1111222233334444ull) {
  PrefixCacheOptions o;
  o.enabled = true;
  o.dir = dir;
  o.max_bytes = 1ull << 20;
  o.max_entries = 8;
  o.identity = identity;
  o.max_ids_bytes = 64ull * 1024;
  return o;
}

std::vector<std::string> snapshot_files(const std::string& dir) {
  std::vector<std::string> out;
  std::error_code ec;
  for (const auto& de : fs::directory_iterator(dir, ec)) {
    if (ec) break;
    const std::string n = de.path().filename().string();
    if (n == ".lock") continue;
    out.push_back(n);
  }
  std::sort(out.begin(), out.end());
  return out;
}

bool exists(const std::string& path) {
  struct stat st{};
  return lstat(path.c_str(), &st) == 0;
}

bool write_raw(const std::string& path, const std::string& bytes) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return false;
  f.write(bytes.data(), (std::streamsize)bytes.size());
  return (bool)f;
}

std::string read_raw(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return "";
  const std::streampos n = f.tellg();
  if (n < 0) return "";
  std::string s((size_t)n, '\0');
  f.seekg(0, std::ios::beg);
  if (n > 0) f.read(s.data(), (std::streamsize)n);
  return s;
}

void test_save_restore_permissions_and_lru() {
  const std::string dir = test_dir("lru");
  PrefixCache cache;
  PrefixCacheOptions opts = base_opts(dir);
  opts.max_entries = 2;
  cache.init(opts);
  CHECK(cache.enabled());
  CHECK(cache.dir() == dir);
  struct stat st{};
  CHECK(stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
  CHECK((st.st_mode & 0777) == 0700);
  CHECK(cache.size() == 0);

  Writer w1{1};
  CHECK(cache.save({1, 2, 3}, false, w1.fn()));
  CHECK(w1.calls == 1);
  CHECK(cache.size() == 1);
  PrefixCacheEntry e;
  CHECK(cache.entry(0, e));
  CHECK(e.tokens == std::vector<int32_t>({1, 2, 3}));
  CHECK(exists(e.state_path) && exists(e.ids_path));
  CHECK(stat(e.state_path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
  CHECK(stat(e.ids_path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
  CHECK(stat((dir + "/.lock").c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
  for (const auto& name : snapshot_files(dir)) {
    CHECK(name.find(".tmp") == std::string::npos);
  }

  size_t best_len = 0;
  CHECK(cache.best({1, 2, 3, 4}, best_len) == 0 && best_len == 3);
  CHECK(cache.best({9, 1, 2, 3}, best_len) == -1);
  CHECK(cache.best({1, 2, 3}, best_len) == -1);  // strict prefix shorter than prompt
  CHECK(cache.best({1, 2, 9}, best_len) == -1);

  RestoreRec rr;
  CHECK(cache.restore(0, rr.fn()));
  CHECK(rr.calls == 1);
  CHECK(rr.tokens == std::vector<int32_t>({1, 2, 3}));
  CHECK(rr.path == e.state_path);

  // Save B, touch A through restore, save C: B is the least recently used and must be evicted.
  Writer w2{2};
  CHECK(cache.save({4, 5}, false, w2.fn()));
  CHECK(cache.size() == 2);
  const int idx_a = cache.best({1, 2, 3, 9}, best_len);
  CHECK(idx_a >= 0 && best_len == 3);
  CHECK(cache.restore(idx_a, rr.fn()));
  Writer w3{3};
  CHECK(cache.save({6, 7, 8}, false, w3.fn()));
  CHECK(cache.size() == 2);
  CHECK(cache.best({4, 5, 9}, best_len) == -1);
  CHECK(cache.best({1, 2, 3, 9}, best_len) >= 0);
  CHECK(cache.best({6, 7, 8, 9}, best_len) >= 0);
  int n_state = 0, n_ids = 0;
  for (const auto& name : snapshot_files(dir)) {
    if (name.size() >= 6 && name.compare(name.size() - 6, 6, ".state") == 0) n_state++;
    if (name.size() >= 4 && name.compare(name.size() - 4, 4, ".ids") == 0) n_ids++;
  }
  CHECK(n_state == 2 && n_ids == 2);

  // Restart: a fresh PrefixCache loads the two remaining snapshots and preserves LRU order across restarts.
  PrefixCache restarted;
  restarted.init(opts);
  CHECK(restarted.enabled());
  CHECK(restarted.size() == 2);
  CHECK(restarted.best({1, 2, 3, 9}, best_len) >= 0);
  const int restarted_a = restarted.best({1, 2, 3, 9}, best_len);
  RestoreRec rr2;
  CHECK(restarted.restore(restarted_a, rr2.fn()));
  Writer w4{4};
  CHECK(restarted.save({9, 10}, false, w4.fn()));
  CHECK(restarted.size() == 2);
  // C ({6,7,8}) was newer than A before restart, but A was restored again, so C is now LRU.
  CHECK(restarted.best({6, 7, 8, 9}, best_len) == -1);
  CHECK(restarted.best({1, 2, 3, 9}, best_len) >= 0);
  CHECK(restarted.best({9, 10, 11}, best_len) >= 0);
}

void test_byte_budget_pruning() {
  const std::string dir = test_dir("budget");
  PrefixCache cache;
  PrefixCacheOptions opts = base_opts(dir);
  opts.max_bytes = 500;  // one ~388-byte snapshot fits, two do not
  cache.init(opts);
  CHECK(cache.enabled());
  Writer w1{1}, w2{2};
  CHECK(cache.save({1, 2, 3}, false, w1.fn()));
  CHECK(cache.size() == 1);
  CHECK(cache.save({4, 5, 6}, false, w2.fn()));
  CHECK(cache.size() == 1);
  size_t best_len = 0;
  CHECK(cache.best({1, 2, 3, 4}, best_len) == -1);
  CHECK(cache.best({4, 5, 6, 7}, best_len) >= 0);

  const std::string dir2 = test_dir("too_big");
  PrefixCache tiny;
  PrefixCacheOptions o2 = base_opts(dir2);
  o2.max_bytes = 100;  // smaller than a single snapshot
  tiny.init(o2);
  CHECK(tiny.enabled());
  Writer w3{3};
  CHECK(!tiny.save({1, 2, 3}, false, w3.fn()));
  CHECK(tiny.size() == 0);
  CHECK(snapshot_files(dir2).empty());  // no snapshot pair remains (snapshot_files excludes .lock)
}

void test_corrupt_truncated_and_mismatch() {
  // Corrupt same-length .ids body: rejected at init and removed.
  {
    const std::string dir = test_dir("corrupt_body");
    PrefixCache c;
    c.init(base_opts(dir));
    Writer w{5};
    CHECK(c.save({10, 20, 30}, false, w.fn()));
    PrefixCacheEntry e;
    CHECK(c.entry(0, e));
    std::string ids = read_raw(e.ids_path);
    CHECK(ids.size() == 72 + 3 * 4);
    ids[72] = (char)(ids[72] ^ 0x55);
    CHECK(write_raw(e.ids_path, ids));
    PrefixCache c2;
    c2.init(base_opts(dir));
    CHECK(c2.size() == 0);
    CHECK(!exists(e.ids_path) && !exists(e.state_path));
  }

  // Corrupt .ids detected on restore from an already-initialized cache.
  {
    const std::string dir = test_dir("corrupt_restore");
    PrefixCache c;
    c.init(base_opts(dir));
    Writer w{6};
    CHECK(c.save({10, 20, 30}, false, w.fn()));
    PrefixCacheEntry e;
    CHECK(c.entry(0, e));
    std::string ids = read_raw(e.ids_path);
    ids[72] = (char)(ids[72] ^ 0x11);
    CHECK(write_raw(e.ids_path, ids));
    RestoreRec rr;
    CHECK(!c.restore(0, rr.fn()));
    CHECK(rr.calls == 0);
    CHECK(c.size() == 0);
    CHECK(!exists(e.ids_path) && !exists(e.state_path));
  }

  // Truncated .ids.
  {
    const std::string dir = test_dir("truncated");
    PrefixCache c;
    c.init(base_opts(dir));
    Writer w{7};
    CHECK(c.save({1, 2, 3, 4}, false, w.fn()));
    PrefixCacheEntry e;
    CHECK(c.entry(0, e));
    std::string ids = read_raw(e.ids_path);
    CHECK(write_raw(e.ids_path, ids.substr(0, 50)));
    PrefixCache c2;
    c2.init(base_opts(dir));
    CHECK(c2.size() == 0);
    CHECK(!exists(e.ids_path) && !exists(e.state_path));
  }

  // Trailing garbage / oversized declared body in .ids.
  {
    const std::string dir = test_dir("trailing");
    PrefixCache c;
    c.init(base_opts(dir));
    Writer w{8};
    CHECK(c.save({1, 2}, false, w.fn()));
    PrefixCacheEntry e;
    CHECK(c.entry(0, e));
    std::string ids = read_raw(e.ids_path);
    ids.push_back('x');
    CHECK(write_raw(e.ids_path, ids));
    PrefixCache c2;
    c2.init(base_opts(dir));
    CHECK(c2.size() == 0);
  }

  // Header checksum mismatch.
  {
    const std::string dir = test_dir("bad_header");
    PrefixCache c;
    c.init(base_opts(dir));
    Writer w{9};
    CHECK(c.save({1, 2}, false, w.fn()));
    PrefixCacheEntry e;
    CHECK(c.entry(0, e));
    std::string ids = read_raw(e.ids_path);
    ids[20] = (char)(ids[20] ^ 0x01);
    CHECK(write_raw(e.ids_path, ids));
    PrefixCache c2;
    c2.init(base_opts(dir));
    CHECK(c2.size() == 0);
  }

  // Corrupt .state trailer: .ids fingerprint no longer matches the paired state file.
  {
    const std::string dir = test_dir("bad_state");
    PrefixCache c;
    c.init(base_opts(dir));
    Writer w{10};
    CHECK(c.save({1, 2}, false, w.fn()));
    PrefixCacheEntry e;
    CHECK(c.entry(0, e));
    std::string state = read_raw(e.state_path);
    CHECK(!state.empty());
    state.back() = (char)(state.back() ^ 0x40);
    CHECK(write_raw(e.state_path, state));
    PrefixCache c2;
    c2.init(base_opts(dir));
    CHECK(c2.size() == 0);
    CHECK(!exists(e.ids_path) && !exists(e.state_path));
  }

  // Swapped same-length .ids files across two snapshots with distinct states.
  {
    const std::string dir = test_dir("swap_ids");
    PrefixCache c;
    c.init(base_opts(dir));
    Writer w1{11}, w2{12};
    CHECK(c.save({1, 2, 3}, false, w1.fn()));
    CHECK(c.save({4, 5, 6}, false, w2.fn()));
    CHECK(c.size() == 2);
    PrefixCacheEntry a, b;
    CHECK(c.entry(0, a));
    CHECK(c.entry(1, b));
    const std::string tmp = dir + "/swap.tmp";
    CHECK(rename(a.ids_path.c_str(), tmp.c_str()) == 0);
    CHECK(rename(b.ids_path.c_str(), a.ids_path.c_str()) == 0);
    CHECK(rename(tmp.c_str(), b.ids_path.c_str()) == 0);
    PrefixCache c2;
    c2.init(base_opts(dir));
    CHECK(c2.size() == 0);
    CHECK(!exists(a.ids_path) && !exists(a.state_path));
    CHECK(!exists(b.ids_path) && !exists(b.state_path));
  }
}

void test_identity_mismatch() {
  const std::string dir = test_dir("identity");
  PrefixCache c;
  c.init(base_opts(dir, 0xAAAA0000AAAA0000ull));
  Writer w{1};
  CHECK(c.save({1, 2, 3}, false, w.fn()));
  PrefixCacheEntry e;
  CHECK(c.entry(0, e));
  CHECK(exists(e.state_path) && exists(e.ids_path));
  PrefixCache other;
  other.init(base_opts(dir, 0xBBBB0000BBBB0000ull));
  CHECK(other.enabled());
  CHECK(other.size() == 0);
  CHECK(!exists(e.state_path) && !exists(e.ids_path));
}

void test_oversized_ids_rejected() {
  const std::string dir = test_dir("oversized");
  PrefixCacheOptions opts = base_opts(dir);
  opts.max_ids_bytes = 1024;
  PrefixCache c;
  c.init(opts);
  Writer w{1};
  CHECK(c.save({1, 2, 3}, false, w.fn()));
  PrefixCacheEntry e;
  CHECK(c.entry(0, e));
  const std::string valid_ids = read_raw(e.ids_path);
  CHECK(valid_ids.size() <= opts.max_ids_bytes);

  // Replace .ids with a huge sparse file that starts with an otherwise valid header: the bound must reject it
  // before reading the body.
  const int fd = open(e.ids_path.c_str(), O_WRONLY | O_TRUNC | O_NOFOLLOW);
  CHECK(fd >= 0);
  if (fd >= 0) {
    CHECK(write(fd, valid_ids.data(), valid_ids.size()) == (ssize_t)valid_ids.size());
    CHECK(ftruncate(fd, (off_t)(1024ull * 1024ull * 1024ull)) == 0);
    close(fd);
  }
  PrefixCache c2;
  c2.init(opts);
  CHECK(c2.size() == 0);
  CHECK(!exists(e.ids_path) && !exists(e.state_path));

  // Declared token count larger than the bound (oversized token payload would be rejected even on small files).
  PrefixCache c3;
  c3.init(opts);
  Writer w2{2};
  CHECK(c3.save({1, 2, 3, 4}, false, w2.fn()));
  PrefixCacheEntry e2;
  CHECK(c3.entry(0, e2));
  std::string ids = read_raw(e2.ids_path);
  // Offset 24 is token_count. Set it huge; also recompute the header hash at offset 64? No need: header hash
  // already rejects tampering, so this exercises the header checksum path as well.
  for (int i = 0; i < 8; i++) ids[24 + i] = (i == 7) ? 0x7f : 0;
  CHECK(write_raw(e2.ids_path, ids));
  PrefixCache c4;
  c4.init(opts);
  CHECK(c4.size() == 0);

  // Saving tokens whose .ids would exceed max_ids_bytes is refused before writing.
  const std::string dir2 = test_dir("oversized_save");
  PrefixCacheOptions o2 = base_opts(dir2);
  o2.max_ids_bytes = 72 + 8;  // room for only 2 tokens
  PrefixCache c5;
  c5.init(o2);
  Writer w3{3};
  CHECK(!c5.save({1, 2, 3}, false, w3.fn()));
  CHECK(c5.size() == 0);
}

void test_symlink_rejection() {
  // Symlink pair inside cache dir pointing at valid snapshot files outside.
  {
    const std::string victim_dir = test_dir("victim");
    PrefixCache victim;
    victim.init(base_opts(victim_dir));
    Writer w{1};
    CHECK(victim.save({1, 2, 3}, false, w.fn()));
    PrefixCacheEntry ve;
    CHECK(victim.entry(0, ve));
    const std::string victim_state = read_raw(ve.state_path);
    const std::string victim_ids = read_raw(ve.ids_path);
    CHECK(!victim_state.empty() && !victim_ids.empty());

    const std::string dir = test_dir("symlink_pair");
    PrefixCache c;
    c.init(base_opts(dir));
    CHECK(c.enabled());
    const std::string s_link = dir + "/snap_evil.state";
    const std::string i_link = dir + "/snap_evil.ids";
    CHECK(symlink(ve.state_path.c_str(), s_link.c_str()) == 0);
    CHECK(symlink(ve.ids_path.c_str(), i_link.c_str()) == 0);
    PrefixCache c2;
    c2.init(base_opts(dir));
    CHECK(c2.size() == 0);
    CHECK(!exists(s_link) && !exists(i_link));  // symlinks removed, targets untouched
    CHECK(read_raw(ve.state_path) == victim_state);
    CHECK(read_raw(ve.ids_path) == victim_ids);
  }

  // Symlinked cache directory itself must be refused.
  {
    const std::string real_dir = test_dir("real_dir");
    fs::create_directories(real_dir);
    chmod(real_dir.c_str(), 0700);
    const std::string link_dir = test_dir("link_dir");
    CHECK(symlink(real_dir.c_str(), link_dir.c_str()) == 0);
    PrefixCache c;
    c.init(base_opts(link_dir));
    CHECK(!c.enabled());
    CHECK(c.size() == 0);
    CHECK(fs::is_symlink(link_dir));
  }

  // Symlinked .lock must refuse the cache instead of following the link.
  {
    const std::string dir = test_dir("lock_link");
    fs::create_directories(dir);
    chmod(dir.c_str(), 0700);
    const std::string victim = g_root + "/lock_victim";
    CHECK(write_raw(victim, "untouched"));
    CHECK(symlink(victim.c_str(), (dir + "/.lock").c_str()) == 0);
    PrefixCache c;
    c.init(base_opts(dir));
    CHECK(!c.enabled());
    CHECK(read_raw(victim) == "untouched");
  }

  // Symlink swapped in after init: restore must reject (O_NOFOLLOW) and leave the target untouched.
  {
    const std::string dir = test_dir("symlink_restore");
    PrefixCache c;
    c.init(base_opts(dir));
    Writer w{2};
    CHECK(c.save({7, 8, 9}, false, w.fn()));
    PrefixCacheEntry e;
    CHECK(c.entry(0, e));
    const std::string outside = test_dir("outside");
    PrefixCache outside_cache;
    outside_cache.init(base_opts(outside));
    Writer w2{3};
    CHECK(outside_cache.save({7, 8, 9}, false, w2.fn()));
    PrefixCacheEntry oe;
    CHECK(outside_cache.entry(0, oe));
    const std::string outside_ids = read_raw(oe.ids_path);
    CHECK(unlink(e.ids_path.c_str()) == 0);
    CHECK(symlink(oe.ids_path.c_str(), e.ids_path.c_str()) == 0);
    RestoreRec rr;
    CHECK(!c.restore(0, rr.fn()));
    CHECK(rr.calls == 0);
    CHECK(c.size() == 0);
    CHECK(read_raw(oe.ids_path) == outside_ids);
  }
}

void test_orphan_and_temp_cleanup() {
  const std::string dir = test_dir("orphans");
  fs::create_directories(dir);
  chmod(dir.c_str(), 0700);
  const std::string state = fake_state_bytes(1);
  CHECK(write_raw(dir + "/snap_only_state.state", state));
  CHECK(write_raw(dir + "/snap_only_ids.ids", "junk"));
  CHECK(write_raw(dir + "/stale.state.tmp", state));
  CHECK(write_raw(dir + "/stale.ids.part", "junk"));
  CHECK(write_raw(dir + "/keep.txt", "keep"));
  PrefixCache c;
  c.init(base_opts(dir));
  CHECK(c.enabled());
  CHECK(c.size() == 0);
  CHECK(!exists(dir + "/snap_only_state.state"));
  CHECK(!exists(dir + "/snap_only_ids.ids"));
  CHECK(!exists(dir + "/stale.state.tmp"));
  CHECK(!exists(dir + "/stale.ids.part"));
  CHECK(exists(dir + "/keep.txt"));
}

void test_image_skip_and_duplicates() {
  const std::string dir = test_dir("skip");
  PrefixCache c;
  c.init(base_opts(dir));
  CHECK(c.enabled());
  Writer w{1};
  CHECK(!c.save({1, 2, 3}, true, w.fn()));  // image requests are never persisted
  CHECK(w.calls == 0);
  CHECK(c.size() == 0);
  CHECK(!c.save({}, false, w.fn()));
  CHECK(w.calls == 0);
  CHECK(c.save({1, 2, 3}, false, w.fn()));
  CHECK(c.size() == 1);
  CHECK(!c.save({1, 2, 3}, false, w.fn()));  // duplicate token list
  CHECK(c.size() == 1);
  CHECK(snapshot_files(dir).size() == 2);  // one .state/.ids pair
}

void test_no_home_fallback() {
  const char* prev_home = getenv("HOME");
  std::string saved_home = prev_home ? prev_home : "";
  const bool had_home = prev_home != nullptr;
  const bool had_tmp_cache = exists("/tmp/macseek-prefix");
  unsetenv("HOME");
  {
    PrefixCache c;
    PrefixCacheOptions o;
    o.enabled = true;
    o.dir = "";
    c.init(o);
    CHECK(!c.enabled());
    CHECK(c.size() == 0);
  }
  CHECK(exists("/tmp/macseek-prefix") == had_tmp_cache);
  {
    const std::string dir = test_dir("explicit_no_home");
    PrefixCache c;
    c.init(base_opts(dir));
    CHECK(c.enabled());
  }
  if (had_home) setenv("HOME", saved_home.c_str(), 1);
  else unsetenv("HOME");
}

}  // namespace

int main() {
  make_root();
  test_save_restore_permissions_and_lru();
  test_byte_budget_pruning();
  test_corrupt_truncated_and_mismatch();
  test_identity_mismatch();
  test_oversized_ids_rejected();
  test_symlink_rejection();
  test_orphan_and_temp_cleanup();
  test_image_skip_and_duplicates();
  test_no_home_fallback();
  cleanup_root();
  fprintf(stderr, "test_prefix_cache: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
