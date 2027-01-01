#include "tok/tokenizer.hpp"
#include "core/model_path.hpp"
#include "gguf/gguf.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <random>
#include <unordered_map>
#include <unordered_set>

namespace ms::tok {

#include "tok/unicode_table.inc"

namespace {

// ------------------------------------------------------------------------------------------------------------
// Unicode helpers
// ------------------------------------------------------------------------------------------------------------

enum UcClass : uint8_t { UC_OTHER = 0, UC_N = 1, UC_L = 2, UC_P = 3, UC_M = 4, UC_S = 5, UC_WS = 6 };

inline uint8_t uc_class(uint32_t cp) {
  if (cp >= 0x110000) return UC_OTHER;
  return kUcStage2[(size_t)kUcStage1[cp >> 8] * 256 + (cp & 255)];
}

// Decode one codepoint with llama.cpp's acceptance rules (overlongs rejected, surrogates accepted, <= 0x10FFFF).
// Returns the sequence length (1..4) or 0 if invalid at s[i].
inline int utf8_decode_lenient(const unsigned char* s, size_t n, size_t i, uint32_t& cp) {
  unsigned char c = s[i];
  if (c < 0x80) { cp = c; return 1; }
  if (!(c & 0x40)) return 0;
  if (!(c & 0x20)) {
    if (i + 1 >= n || (s[i + 1] & 0xC0) != 0x80) return 0;
    cp = ((uint32_t)(c & 0x1F) << 6) | (s[i + 1] & 0x3F);
    return cp < 0x80 ? 0 : 2;
  }
  if (!(c & 0x10)) {
    if (i + 2 >= n || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80) return 0;
    cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
    return cp < 0x800 ? 0 : 3;
  }
  if (!(c & 0x08)) {
    if (i + 3 >= n || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80 || (s[i + 3] & 0xC0) != 0x80) return 0;
    cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(s[i + 1] & 0x3F) << 12) | ((uint32_t)(s[i + 2] & 0x3F) << 6) |
         (s[i + 3] & 0x3F);
    return (cp < 0x10000 || cp > 0x10FFFF) ? 0 : 4;
  }
  return 0;
}

inline void utf8_put(std::string& s, uint32_t cp) {
  if (cp < 0x80) s += (char)cp;
  else if (cp < 0x800) { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
  else if (cp < 0x10000) { s += (char)(0xE0 | (cp >> 12)); s += (char)(0x80 | ((cp >> 6) & 63)); s += (char)(0x80 | (cp & 63)); }
  else { s += (char)(0xF0 | (cp >> 18)); s += (char)(0x80 | ((cp >> 12) & 63)); s += (char)(0x80 | ((cp >> 6) & 63)); s += (char)(0x80 | (cp & 63)); }
}

// GPT-2 bytes_to_unicode().
struct ByteMap {
  uint32_t byte_to_cp[256];
  int16_t cp_to_byte[512];
  ByteMap() {
    for (auto& v : cp_to_byte) v = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
      bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      byte_to_cp[b] = direct ? (uint32_t)b : (uint32_t)(256 + n++);
      cp_to_byte[byte_to_cp[b]] = (int16_t)b;
    }
  }
};
const ByteMap& byte_map() {
  static const ByteMap m;
  return m;
}

// ------------------------------------------------------------------------------------------------------------
// Pre-tokenizer predicate tables over the "collapsed" byte of each codepoint (llama.cpp convention):
// ASCII codepoints are themselves; others: White_Space -> 0x0B, N -> 0xD1, L -> 0xD2, P -> 0xD3, M -> 0xD4,
// S -> 0xD5, anything else -> 0xD0. CJK/kana codepoints [一-龥぀-ゟ゠-ヿ] use 0xE0..0xE6 for the same
// seven Unicode categories so pass2 reads sc.cls directly without keeping a separate codepoint array.
// ------------------------------------------------------------------------------------------------------------

constexpr uint8_t kCollapse[7] = {0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0x0B};
constexpr uint8_t kCollapseCjk[7] = {0xE0, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6};

struct Preds {
  bool N[256], L[256], LM[256], PS[256], X[256], Space[256], AsciiPunct[256], Alpha[256], CRLF[256], Cjk[256];
  Preds() {
    memset(this, 0, sizeof *this);
    for (int b = 0; b < 256; b++) {
      bool asciiAlpha = (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z');
      bool asciiPunct = (b >= 0x21 && b <= 0x2F) || (b >= 0x3A && b <= 0x40) || (b >= 0x5B && b <= 0x60) ||
                        (b >= 0x7B && b <= 0x7E);
      Alpha[b] = asciiAlpha;
      AsciiPunct[b] = asciiPunct;
      N[b] = (b >= '0' && b <= '9') || b == 0xD1 || b == 0xE1;
      L[b] = asciiAlpha || b == 0xD2 || b == 0xE2;
      LM[b] = L[b] || b == 0xD4 || b == 0xE4;
      PS[b] = asciiPunct || b == 0xD3 || b == 0xD5 || b == 0xE3 || b == 0xE5;
      Space[b] = b == ' ' || (b >= 0x09 && b <= 0x0D) || b == 0xE6;  // std::regex \s in the "C" locale
      CRLF[b] = b == '\r' || b == '\n';
      X[b] = !(b == '\r' || b == '\n' || L[b] || PS[b]);  // [^\r\n\p{L}\p{P}\p{S}]
      Cjk[b] = b >= 0xE0 && b <= 0xE6;
    }
  }
};
const Preds& preds() {
  static const Preds p;
  return p;
}

inline bool is_cjk_kana(uint32_t cp) {  // [一-龥぀-ゟ゠-ヿ]
  return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x309F) || (cp >= 0x30A0 && cp <= 0x30FF);
}

// ------------------------------------------------------------------------------------------------------------
// Merge table: open addressing (left_id, right_id) -> (rank, merged_id)
// ------------------------------------------------------------------------------------------------------------
struct MergeTable {
  struct Slot {
    uint64_t key;
    int32_t rank;
    int32_t id;
  };
  std::vector<Slot> slots;
  uint64_t mask = 0;
  static constexpr uint64_t kEmpty = ~0ull;
  static inline uint64_t hash(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    return k;
  }
  void init(size_t n) {
    size_t cap = 1;
    while (cap < n * 2) cap <<= 1;
    slots.assign(cap, Slot{kEmpty, 0, 0});
    mask = cap - 1;
  }
  void insert(int32_t a, int32_t b, int32_t rank, int32_t id) {
    uint64_t k = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    for (uint64_t h = hash(k) & mask;; h = (h + 1) & mask) {
      if (slots[h].key == kEmpty) { slots[h] = Slot{k, rank, id}; return; }
      if (slots[h].key == k) return;  // keep the first (lowest) rank
    }
  }
  inline const Slot* find(int32_t a, int32_t b) const {
    uint64_t k = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    for (uint64_t h = hash(k) & mask;; h = (h + 1) & mask) {
      const Slot& s = slots[h];
      if (s.key == k) return &s;
      if (s.key == kEmpty) return nullptr;
    }
  }
};

struct TrieNode {
  std::vector<std::pair<uint8_t, int32_t>> next;  // sorted by byte
  int32_t token = -1;
};

struct StrHash {
  uint64_t seed = 0;
  StrHash() = default;
  explicit StrHash(uint64_t s) : seed(s) {}
  size_t operator()(std::string_view s) const noexcept {
    // Seeded FNV-1a 64 over up to the whole piece (pieces are short)
    uint64_t h = 1469598103934665603ull ^ seed;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    h ^= seed;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return (size_t)h;
  }
};

inline uint64_t next_hash_seed() {
  thread_local uint64_t state = [] {
    std::random_device rd;
    uint64_t a = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    uint64_t b = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    return a ^ (b * 0x9e3779b97f4a7c15ull);
  }();
  uint64_t z = (state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// Flat open-addressing piece cache with O(1) generation-stamp invalidation.
struct PieceCache {
  struct Slot {
    uint64_t hash;
    const char* key_ptr;
    uint32_t start;
    uint32_t len;
    uint32_t gen;
    uint32_t key_len;
  };
  std::vector<Slot> slots;
  size_t mask = 0;
  size_t count = 0;
  uint32_t gen = 1;
  StrHash hasher;

  PieceCache() : hasher(next_hash_seed()) {}

  void clear() noexcept {
    count = 0;
    if (slots.empty()) return;
    if (++gen == 0) {
      for (auto& s : slots) s.gen = 0;
      gen = 1;
    }
  }

  void reset_if_oversized(size_t max_slots) {
    clear();
    if (slots.size() > max_slots) {
      std::vector<Slot>().swap(slots);
      mask = 0;
      gen = 1;
      hasher = StrHash(next_hash_seed());
    }
  }

  void ensure_capacity(size_t min_entries) {
    size_t need = 128;
    while (need < min_entries * 2) need <<= 1;
    if (slots.size() >= need) return;
    rehash(need);
  }

  void rehash(size_t new_cap) {
    std::vector<Slot> next(new_cap);
    const size_t new_mask = new_cap - 1;
    if (count > 0) {
      for (const auto& s : slots) {
        if (s.gen != gen) continue;
        size_t idx = (size_t)s.hash & new_mask;
        while (next[idx].gen == gen) idx = (idx + 1) & new_mask;
        next[idx] = s;
      }
    }
    slots.swap(next);
    mask = new_mask;
  }

  inline const Slot* find(std::string_view key, uint64_t& out_hash) const noexcept {
    out_hash = (uint64_t)hasher(key);
    if (slots.empty()) return nullptr;
    size_t idx = (size_t)out_hash & mask;
    for (;;) {
      const Slot& s = slots[idx];
      if (s.gen != gen) return nullptr;
      if (s.hash == out_hash && s.key_len == key.size() &&
          (s.key_len == 0 || std::memcmp(s.key_ptr, key.data(), s.key_len) == 0)) {
        return &s;
      }
      idx = (idx + 1) & mask;
    }
  }

  inline void insert(std::string_view key, uint64_t h, uint32_t start, uint32_t len) {
    if (slots.empty() || (count + 1) * 2 > slots.size()) {
      rehash(slots.empty() ? 128 : slots.size() * 2);
    }
    size_t idx = (size_t)h & mask;
    for (;;) {
      Slot& s = slots[idx];
      if (s.gen != gen) {
        s = Slot{h, key.data(), start, len, gen, (uint32_t)key.size()};
        count++;
        return;
      }
      if (s.hash == h && s.key_len == key.size() &&
          (s.key_len == 0 || std::memcmp(s.key_ptr, key.data(), s.key_len) == 0)) {
        return;
      }
      idx = (idx + 1) & mask;
    }
  }
};

// ------------------------------------------------------------------------------------------------------------
// Token table: open addressing token text -> token id (indices into VocabData::tokens)
// ------------------------------------------------------------------------------------------------------------
struct TokenTable {
  std::vector<int32_t> slots;
  size_t mask = 0;
  StrHash hasher;
  static constexpr int32_t kEmpty = -1;

  void clear() {
    slots.clear();
    mask = 0;
  }

  void build(const std::vector<std::string>& tokens) {
    const size_t n = tokens.size();
    if (n == 0) {
      clear();
      return;
    }
    size_t cap = 1;
    while (cap < n * 2) cap <<= 1;
    slots.assign(cap, kEmpty);
    mask = cap - 1;
    hasher = StrHash(next_hash_seed());
    for (size_t i = 0; i < n; i++) {
      const std::string_view key = tokens[i];
      for (size_t h = hasher(key) & mask;; h = (h + 1) & mask) {
        const int32_t cur = slots[h];
        if (cur == kEmpty) {
          slots[h] = (int32_t)i;
          break;
        }
        if (tokens[(size_t)cur] == key) break;  // first wins
      }
    }
  }

  inline int32_t find(const std::vector<std::string>& tokens, std::string_view key) const {
    if (slots.empty()) return -1;
    for (size_t h = hasher(key) & mask;; h = (h + 1) & mask) {
      const int32_t cur = slots[h];
      if (cur == kEmpty) return -1;
      if (tokens[(size_t)cur] == key) return cur;
    }
  }
};

}  // namespace

// ------------------------------------------------------------------------------------------------------------

struct Tokenizer::Impl {
  VocabData v;
  std::vector<std::string> pieces;  // decoded bytes per token
  TokenTable text_to_id;            // indices into v.tokens
  int32_t byte_tok[256];
  MergeTable merges;
  // special-token partition (llama.cpp order: text length descending, std::sort on ids ascending)
  std::vector<int32_t> specials;
  std::vector<int32_t> special_rank;  // per token id, -1 if not special
  std::vector<TrieNode> trie;
  bool trie_first[256] = {};

  // ---- BPE ----
  void bpe(const unsigned char* s, size_t n, std::vector<int32_t>& out) const {
    if (n == 1) { out.push_back(byte_tok[s[0]]); return; }
    if (n <= 96) { bpe_small(s, n, out); return; }
    bpe_large(s, n, out);
  }

  // O(n^2) for short pieces: repeatedly merge the lowest-rank adjacent pair (leftmost on ties).
  void bpe_small(const unsigned char* s, size_t n, std::vector<int32_t>& out) const {
    int32_t ids[96];
    int32_t rk[96];  // rank of pair (i, i+1), INT32_MAX if none
    int32_t mid[96];
    size_t m = n;
    for (size_t i = 0; i < n; i++) ids[i] = byte_tok[s[i]];
    auto pair = [&](size_t i) {
      const MergeTable::Slot* sl = merges.find(ids[i], ids[i + 1]);
      if (sl) { rk[i] = sl->rank; mid[i] = sl->id; } else { rk[i] = INT32_MAX; }
    };
    for (size_t i = 0; i + 1 < m; i++) pair(i);
    while (m > 1) {
      size_t best = 0;
      int32_t br = rk[0];
      for (size_t i = 1; i + 1 < m; i++)
        if (rk[i] < br) { br = rk[i]; best = i; }
      if (br == INT32_MAX) break;
      ids[best] = mid[best];
      // remove ids[best+1]
      for (size_t i = best + 1; i + 1 < m; i++) { ids[i] = ids[i + 1]; rk[i] = rk[i + 1]; mid[i] = mid[i + 1]; }
      m--;
      if (best > 0) pair(best - 1);
      if (best + 1 < m) pair(best);
    }
    out.insert(out.end(), ids, ids + m);
  }

  // Heap + linked list (same semantics as llama.cpp's llm_bigram_bpe queue) for long pieces.
  void bpe_large(const unsigned char* s, size_t n, std::vector<int32_t>& out) const {
    struct Sym { int32_t id; int32_t prev, next; bool alive; };
    std::vector<Sym> sy(n);
    for (size_t i = 0; i < n; i++) sy[i] = Sym{byte_tok[s[i]], (int32_t)i - 1, i + 1 < n ? (int32_t)i + 1 : -1, true};
    struct Big { int32_t rank; int32_t left, right; int32_t lid, rid; };
    auto cmp = [](const Big& a, const Big& b) { return a.rank > b.rank || (a.rank == b.rank && a.left > b.left); };
    std::priority_queue<Big, std::vector<Big>, decltype(cmp)> q(cmp);
    auto add = [&](int32_t l, int32_t r) {
      if (l < 0 || r < 0) return;
      const MergeTable::Slot* sl = merges.find(sy[l].id, sy[r].id);
      if (sl) q.push(Big{sl->rank, l, r, sy[l].id, sy[r].id});
    };
    for (size_t i = 0; i + 1 < n; i++) add((int32_t)i, (int32_t)i + 1);
    while (!q.empty()) {
      Big b = q.top();
      q.pop();
      Sym& L = sy[b.left];
      Sym& R = sy[b.right];
      if (!L.alive || !R.alive || L.next != b.right || L.id != b.lid || R.id != b.rid) continue;  // stale
      const MergeTable::Slot* sl = merges.find(L.id, R.id);
      L.id = sl->id;
      R.alive = false;
      L.next = R.next;
      if (R.next >= 0) sy[R.next].prev = b.left;
      add(L.prev, b.left);
      add(b.left, L.next);
    }
    for (int32_t i = 0; i >= 0; i = sy[i].next) out.push_back(sy[i].id);
  }

  // ---- special-token partition fragment & occurrence ----
  struct Frag {
    size_t off, len;
    int32_t id;  // -1 = raw text
  };
  struct Occ {
    int32_t rank;
    uint32_t pos;
    uint32_t len;
    int32_t id;
  };

  // ---- pre-tokenizer + BPE over one raw fragment ----
  struct Scratch {
    std::vector<uint32_t> off;  // byte offset of codepoint i (size n+1)
    std::vector<uint8_t> cls;   // collapsed byte per codepoint (with CJK/kana folded into 0xE0..0xE6)
    std::string sanitized;
    PieceCache cache;           // piece -> (start,len) in ids_store
    std::vector<int32_t> ids_store;
    std::vector<Frag> frags;
    std::vector<Occ> occ;
    std::vector<Occ> acc;
    std::vector<uint32_t> coords;
    std::vector<uint32_t> bit;
  };

  template <class Emit>
  void pretok(std::string_view frag, Scratch& sc, bool& sanitized_out, Emit&& emit) const {
    const unsigned char* s = (const unsigned char*)frag.data();
    const size_t n = frag.size();
    sc.off.clear();
    sc.cls.clear();
    sc.off.reserve(n + 1);
    sc.cls.reserve(n);

    // Single-pass UTF-8 decode + lazy sanitization into sc.sanitized only on invalid bytes.
    size_t i = 0;
    bool has_invalid = false;
    for (; i < n;) {
      const unsigned char b0 = s[i];
      if (b0 < 0x80) {
        sc.off.push_back((uint32_t)i);
        sc.cls.push_back(b0);
        i++;
        continue;
      }
      uint32_t cp;
      int len = utf8_decode_lenient(s, n, i, cp);
      if (len == 0) {
        has_invalid = true;
        break;
      }
      sc.off.push_back((uint32_t)i);
      const uint8_t uc = uc_class(cp);
      sc.cls.push_back(is_cjk_kana(cp) ? kCollapseCjk[uc] : kCollapse[uc]);
      i += (size_t)len;
    }
    if (has_invalid) {
      sc.sanitized.assign(frag.data(), i);
      const uint8_t fffd_cls = kCollapse[uc_class(0xFFFD)];
      while (i < n) {
        const unsigned char b0 = s[i];
        if (b0 < 0x80) {
          sc.off.push_back((uint32_t)sc.sanitized.size());
          sc.sanitized.push_back((char)b0);
          sc.cls.push_back(b0);
          i++;
          continue;
        }
        uint32_t cp;
        int len = utf8_decode_lenient(s, n, i, cp);
        if (len == 0) {
          sc.off.push_back((uint32_t)sc.sanitized.size());
          sc.sanitized.append("\xEF\xBF\xBD", 3);
          sc.cls.push_back(fffd_cls);
          i++;
          continue;
        }
        sc.off.push_back((uint32_t)sc.sanitized.size());
        sc.sanitized.append(frag.data() + i, (size_t)len);
        const uint8_t uc = uc_class(cp);
        sc.cls.push_back(is_cjk_kana(cp) ? kCollapseCjk[uc] : kCollapse[uc]);
        i += (size_t)len;
      }
    }
    const std::string_view active = has_invalid ? std::string_view(sc.sanitized) : frag;
    sc.off.push_back((uint32_t)active.size());
    sanitized_out = has_invalid;

    const size_t m = sc.cls.size();
    const uint8_t* c = sc.cls.data();
    const Preds& P = preds();

    auto emit_piece = [&](size_t a, size_t b) { emit(active.substr(sc.off[a], sc.off[b] - sc.off[a])); };

    // regex 3: [punct][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ |
    //          \s+(?!\S) | \s+
    auto match3 = [&](size_t i, size_t e) -> size_t {
      const uint8_t b = c[i];
      const bool has1 = i + 1 < e;
      if (P.AsciiPunct[b] && has1 && P.Alpha[c[i + 1]]) {
        size_t j = i + 2;
        while (j < e && P.Alpha[c[j]]) j++;
        return j;
      }
      if (P.X[b] && has1 && P.LM[c[i + 1]]) {
        size_t j = i + 2;
        while (j < e && P.LM[c[j]]) j++;
        return j;
      }
      if (P.LM[b]) {
        size_t j = i + 1;
        while (j < e && P.LM[c[j]]) j++;
        return j;
      }
      if ((b == ' ' && has1 && P.PS[c[i + 1]]) || P.PS[b]) {
        size_t j = (b == ' ') ? i + 2 : i + 1;
        while (j < e && P.PS[c[j]]) j++;
        while (j < e && P.CRLF[c[j]]) j++;
        return j;
      }
      if (P.Space[b]) {
        size_t k = i;
        size_t last_nl = SIZE_MAX;
        while (k < e && P.Space[c[k]]) {
          if (P.CRLF[c[k]]) last_nl = k;
          k++;
        }
        if (last_nl != SIZE_MAX) return last_nl + 1;  // \s*[\r\n]+
        if (k == e) return k;                         // \s+(?!\S) at chunk end
        if (k - 1 > i) return k - 1;                  // \s+(?!\S) leaving one space
        return k;                                     // \s+
      }
      return i;
    };
    auto pass3 = [&](size_t s0, size_t e) {
      size_t i = s0, gap = s0;
      while (i < e) {
        size_t j = match3(i, e);
        if (j > i) {
          if (gap < i) emit_piece(gap, i);
          emit_piece(i, j);
          i = gap = j;
        } else {
          i++;
        }
      }
      if (gap < e) emit_piece(gap, e);
    };
    // regex 2: [一-龥぀-ゟ゠-ヿ]+
    auto pass2 = [&](size_t s0, size_t e) {
      size_t i = s0, gap = s0;
      while (i < e) {
        if (P.Cjk[c[i]]) {
          size_t j = i + 1;
          while (j < e && P.Cjk[c[j]]) j++;
          if (gap < i) pass3(gap, i);
          pass3(i, j);
          i = gap = j;
        } else {
          i++;
        }
      }
      if (gap < e) pass3(gap, e);
    };
    // regex 1: \p{N}{1,3}
    size_t pos = 0, gap = 0;
    while (pos < m) {
      if (P.N[c[pos]]) {
        size_t j = pos + 1;
        while (j < m && j < pos + 3 && P.N[c[j]]) j++;
        if (gap < pos) pass2(gap, pos);
        pass2(pos, j);
        pos = gap = j;
      } else {
        pos++;
      }
    }
    if (gap < m) pass2(gap, m);
  }

  void encode_raw(std::string_view frag, std::vector<int32_t>& out, Scratch& sc, bool use_cache) const {
    if (frag.empty()) return;
    static constexpr size_t kMaxBpePieceBytes = 4096;
    static constexpr size_t kMaxCacheEntries = 65536;
    // NB: if sanitized, pieces point into sc.sanitized; cached views must not outlive it -> skip cache then.
    bool sanitized = false;
    pretok(frag, sc, sanitized, [&](std::string_view piece) {
      if (use_cache && !sanitized && piece.size() <= 48) {
        uint64_t h = 0;
        if (const PieceCache::Slot* sl = sc.cache.find(piece, h)) {
          out.insert(out.end(), sc.ids_store.begin() + sl->start,
                     sc.ids_store.begin() + sl->start + sl->len);
          return;
        }
        size_t before = out.size();
        bpe((const unsigned char*)piece.data(), piece.size(), out);
        if (sc.cache.count < kMaxCacheEntries) {
          uint32_t start = (uint32_t)sc.ids_store.size();
          sc.ids_store.insert(sc.ids_store.end(), out.begin() + (long)before, out.end());
          sc.cache.insert(piece, h, start, (uint32_t)(out.size() - before));
        }
        return;
      }
      if (piece.size() <= kMaxBpePieceBytes) {
        bpe((const unsigned char*)piece.data(), piece.size(), out);
        return;
      }
      const unsigned char* p = (const unsigned char*)piece.data();
      const size_t len = piece.size();
      for (size_t off = 0; off < len;) {
        size_t end = std::min(off + kMaxBpePieceBytes, len);
        if (end < len) {
          while (end > off && (p[end] & 0xC0) == 0x80) end--;
          if (end == off) end = std::min(off + kMaxBpePieceBytes, len);
        }
        bpe(p + off, end - off, out);
        off = end;
      }
    });
  }

  // ---- special-token partition ----
  void partition(std::string_view text, bool parse_special, Scratch& sc) const {
    auto& occ = sc.occ;
    auto& frags = sc.frags;
    occ.clear();
    const unsigned char* s = (const unsigned char*)text.data();
    const size_t n = text.size();
    for (size_t p = 0; p < n; p++) {
      if (!trie_first[s[p]]) continue;
      int32_t node = 0;
      for (size_t q = p; q < n; q++) {
        const auto& nx = trie[(size_t)node].next;
        auto it = std::lower_bound(nx.begin(), nx.end(), std::make_pair(s[q], (int32_t)-1));
        if (it == nx.end() || it->first != s[q]) break;
        node = it->second;
        int32_t tid = trie[(size_t)node].token;
        if (tid >= 0) {
          TokenType t = (TokenType)v.types[(size_t)tid];
          if (parse_special || !(t == kTokControl || t == kTokUnknown))
            occ.push_back(Occ{special_rank[(size_t)tid], (uint32_t)p, (uint32_t)(q + 1 - p), tid});
        }
      }
    }
    frags.clear();
    if (occ.empty()) { frags.push_back(Frag{0, n, -1}); return; }
    std::sort(occ.begin(), occ.end(), [](const Occ& a, const Occ& b) {
      return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos);
    });
    // Accept greedily in priority order if not overlapping an accepted interval.
    auto emit_frags = [&](const std::vector<Occ>& acc) {
      size_t cur = 0;
      for (const Occ& o : acc) {
        if (o.pos > cur) frags.push_back(Frag{cur, o.pos - cur, -1});
        frags.push_back(Frag{o.pos, o.len, o.id});
        cur = (size_t)o.pos + o.len;
      }
      if (cur < n) frags.push_back(Frag{cur, n - cur, -1});
    };
    auto& acc = sc.acc;
    acc.clear();
    if (occ.size() <= 64) {
      acc.reserve(occ.size());
      for (const Occ& o : occ) {
        const size_t o_end = (size_t)o.pos + o.len;
        auto it = std::lower_bound(acc.begin(), acc.end(), o.pos,
                                   [](const Occ& a, uint32_t p) { return a.pos < p; });
        if (it != acc.end() && (size_t)it->pos < o_end) continue;
        if (it != acc.begin()) {
          auto prev = std::prev(it);
          if ((size_t)prev->pos + prev->len > o.pos) continue;
        }
        acc.insert(it, o);
      }
      emit_frags(acc);
    } else {
      // Coordinate-compress interval endpoints and track occupied elementary intervals in a Fenwick tree.
      // Each elementary interval is marked at most once, so total BIT updates are O(E log E).
      auto& coords = sc.coords;
      coords.clear();
      coords.reserve(occ.size() * 2);
      for (const Occ& o : occ) {
        coords.push_back(o.pos);
        coords.push_back(o.pos + o.len);
      }
      std::sort(coords.begin(), coords.end());
      coords.erase(std::unique(coords.begin(), coords.end()), coords.end());
      const size_t E = coords.size() - 1;
      auto& bit = sc.bit;
      bit.assign(E + 1, 0);
      auto bit_sum = [&](size_t idx) -> uint32_t {
        uint32_t sum = 0;
        for (; idx > 0; idx -= idx & -idx) sum += bit[idx];
        return sum;
      };
      auto bit_add = [&](size_t idx) {
        for (size_t k = idx + 1; k <= E; k += k & -k) bit[k]++;
      };
      acc.reserve(occ.size());
      for (const Occ& o : occ) {
        const size_t l = (size_t)(std::lower_bound(coords.begin(), coords.end(), o.pos) - coords.begin());
        const size_t r = (size_t)(std::lower_bound(coords.begin(), coords.end(), o.pos + o.len) - coords.begin());
        if (bit_sum(r) != bit_sum(l)) continue;
        for (size_t k = l; k < r; k++) bit_add(k);
        acc.push_back(o);
      }
      std::sort(acc.begin(), acc.end(), [](const Occ& a, const Occ& b) { return a.pos < b.pos; });
      emit_frags(acc);
    }
  }
};

// ------------------------------------------------------------------------------------------------------------
// GGUF metadata reader (delegates to shared src/gguf key-filtered reader; tokenizer.* keys only)
// ------------------------------------------------------------------------------------------------------------

bool read_gguf_vocab(const std::string& path, VocabData& out, std::string* err) {
  static const std::unordered_set<std::string> kTokKeys = {
      "tokenizer.ggml.model",
      "tokenizer.ggml.pre",
      "tokenizer.chat_template",
      "tokenizer.ggml.tokens",
      "tokenizer.ggml.merges",
      "tokenizer.ggml.token_type",
      "tokenizer.ggml.bos_token_id",
      "tokenizer.ggml.eos_token_id",
      "tokenizer.ggml.padding_token_id",
      "tokenizer.ggml.add_bos_token",
      "tokenizer.ggml.add_eos_token",
  };
  std::unordered_map<std::string, ms::KvValue> kv;
  if (!ms::read_gguf_metadata(path, &kTokKeys, kv, err)) return false;

  out = VocabData();
  auto take_str = [&](const char* key, std::string& dst) {
    auto it = kv.find(key);
    if (it != kv.end() && it->second.type == ms::KvType::STR) dst = std::move(it->second.s);
  };
  auto take_str_arr = [&](const char* key, std::vector<std::string>& dst) {
    auto it = kv.find(key);
    if (it != kv.end() && it->second.type == ms::KvType::ARR && it->second.arr_type == ms::KvType::STR)
      dst = std::move(it->second.as);
  };
  auto take_int = [&](const char* key, int32_t& dst) {
    auto it = kv.find(key);
    if (it != kv.end() && it->second.type != ms::KvType::ARR && it->second.is_int())
      dst = (int32_t)it->second.i;
  };
  auto take_bool = [&](const char* key, bool& dst) {
    auto it = kv.find(key);
    if (it != kv.end() && it->second.type != ms::KvType::ARR && it->second.is_int())
      dst = it->second.i != 0;
  };

  take_str("tokenizer.ggml.model", out.model);
  take_str("tokenizer.ggml.pre", out.pre);
  take_str("tokenizer.chat_template", out.chat_template);
  take_str_arr("tokenizer.ggml.tokens", out.tokens);
  take_str_arr("tokenizer.ggml.merges", out.merges);
  if (auto it = kv.find("tokenizer.ggml.token_type");
      it != kv.end() && it->second.type == ms::KvType::ARR && it->second.is_int()) {
    const auto& src = it->second.ai;
    out.types.resize(src.size());
    for (size_t i = 0; i < src.size(); i++) out.types[i] = (int32_t)src[i];
  }
  take_int("tokenizer.ggml.bos_token_id", out.bos);
  take_int("tokenizer.ggml.eos_token_id", out.eos);
  take_int("tokenizer.ggml.padding_token_id", out.pad);
  take_bool("tokenizer.ggml.add_bos_token", out.add_bos);
  take_bool("tokenizer.ggml.add_eos_token", out.add_eos);

  if (out.tokens.empty()) {
    if (err) *err = path + ": no tokenizer.ggml.tokens";
    return false;
  }
  return true;
}

// ------------------------------------------------------------------------------------------------------------

Tokenizer::Tokenizer() : d_(std::make_unique<Impl>()) {}
Tokenizer::~Tokenizer() = default;

std::unique_ptr<Tokenizer> Tokenizer::load_from_gguf(const std::string& path, std::string* err) {
  VocabData vd;
  if (!read_gguf_vocab(path, vd, err)) return nullptr;
  auto t = std::make_unique<Tokenizer>();
  if (!t->init(std::move(vd), err)) return nullptr;
  return t;
}

bool Tokenizer::init(VocabData data, std::string* err) {
  auto fail = [&](const std::string& m) {
    if (err) *err = m;
    return false;
  };
  Impl& d = *d_;
  d.text_to_id.clear();
  d.v = std::move(data);
  if (d.v.model != "gpt2") return fail("unsupported tokenizer model '" + d.v.model + "' (need gpt2)");
  if (d.v.pre != "joyai-llm" && d.v.pre != "deepseek-v3" && d.v.pre != "hunyuan-dense")
    return fail("unsupported pre-tokenizer '" + d.v.pre + "'");
  const size_t n = d.v.tokens.size();
  auto check_special_id = [&](const char* name, int32_t id) -> bool {
    if (id < -1 || (id >= 0 && (size_t)id >= n)) {
      return fail("invalid " + std::string(name) + " token id " + std::to_string(id) +
                  " (vocab size " + std::to_string(n) + ")");
    }
    return true;
  };
  if (!check_special_id("bos", d.v.bos) || !check_special_id("eos", d.v.eos) || !check_special_id("pad", d.v.pad)) {
    return false;
  }
  if (d.v.types.size() != n) d.v.types.assign(n, kTokNormal);
  d.text_to_id.build(d.v.tokens);

  // decoded pieces
  const ByteMap& bm = byte_map();
  d.pieces.assign(n, std::string());
  for (size_t i = 0; i < n; i++) {
    const std::string& t = d.v.tokens[i];
    TokenType ty = (TokenType)d.v.types[i];
    if (ty == kTokControl || ty == kTokUserDefined || ty == kTokUnknown) { d.pieces[i] = t; continue; }
    if (ty == kTokUnused) continue;
    std::string out;
    const unsigned char* s = (const unsigned char*)t.data();
    for (size_t k = 0; k < t.size();) {
      uint32_t cp;
      int len = utf8_decode_lenient(s, t.size(), k, cp);
      if (!len) { out += (char)s[k]; k++; continue; }
      if (cp < 512 && bm.cp_to_byte[cp] >= 0) out += (char)bm.cp_to_byte[cp];
      else out.append(t, k, (size_t)len);  // not byte-level: keep as is
      k += (size_t)len;
    }
    d.pieces[i] = std::move(out);
  }

  // byte tokens
  for (int b = 0; b < 256; b++) {
    std::string s;
    utf8_put(s, bm.byte_to_cp[b]);
    int32_t id = d.text_to_id.find(d.v.tokens, s);
    if (id < 0) return fail("vocab lacks byte token for byte " + std::to_string(b));
    d.byte_tok[b] = id;
  }

  // merges -> id table
  d.merges.init(d.v.merges.size());
  size_t bad = 0;
  std::string ab;
  ab.reserve(64);
  for (size_t r = 0; r < d.v.merges.size(); r++) {
    const std::string& m = d.v.merges[r];
    size_t sp = m.find(' ', 1);
    if (sp == std::string::npos) { bad++; continue; }
    std::string_view a(m.data(), sp), bstr(m.data() + sp + 1, m.size() - sp - 1);
    int32_t ia = d.text_to_id.find(d.v.tokens, a);
    if (ia < 0) { bad++; continue; }
    int32_t ib = d.text_to_id.find(d.v.tokens, bstr);
    if (ib < 0) { bad++; continue; }
    ab.assign(a);
    ab.append(bstr);
    int32_t iab = d.text_to_id.find(d.v.tokens, ab);
    if (iab < 0) { bad++; continue; }
    d.merges.insert(ia, ib, (int32_t)r, iab);
  }
  if (bad) return fail(std::to_string(bad) + " merges reference tokens missing from the vocab (id-BPE not exact)");

  // special tokens (llama.cpp: CONTROL | USER_DEFINED | UNKNOWN, sorted by text length desc with std::sort)
  d.specials.clear();
  for (size_t i = 0; i < n; i++) {
    TokenType ty = (TokenType)d.v.types[i];
    if (ty == kTokControl || ty == kTokUserDefined || ty == kTokUnknown) d.specials.push_back((int32_t)i);
  }
  const auto& toks = d.v.tokens;
  std::sort(d.specials.begin(), d.specials.end(),
            [&](int32_t a, int32_t b) { return toks[(size_t)a].size() > toks[(size_t)b].size(); });
  d.special_rank.assign(n, -1);
  for (size_t r = 0; r < d.specials.size(); r++) d.special_rank[(size_t)d.specials[r]] = (int32_t)r;
  d.trie.assign(1, TrieNode());
  memset(d.trie_first, 0, sizeof d.trie_first);
  for (int32_t id : d.specials) {
    const std::string& t = toks[(size_t)id];
    if (t.empty()) continue;
    d.trie_first[(unsigned char)t[0]] = true;
    int32_t node = 0;
    for (unsigned char c : t) {
      auto& nx = d.trie[(size_t)node].next;
      auto it = std::lower_bound(nx.begin(), nx.end(), std::make_pair(c, (int32_t)-1));
      if (it != nx.end() && it->first == c) { node = it->second; continue; }
      int32_t nn = (int32_t)d.trie.size();
      nx.insert(it, std::make_pair(c, nn));
      d.trie.emplace_back();
      node = nn;
    }
    if (d.trie[(size_t)node].token < 0) d.trie[(size_t)node].token = id;
  }
  return true;
}

void Tokenizer::encode_append(std::string_view text, std::vector<int32_t>& out, bool parse_special) const {
  if (text.empty()) return;
  static constexpr size_t kMaxScratchVecCap = 262144;
  static constexpr size_t kMaxScratchStrCap = 65536;
  static constexpr size_t kMaxScratchFragsCap = 4096;
  static constexpr size_t kMaxScratchPartitionCap = 4096;
  static constexpr size_t kMaxScratchCacheSlots = 65536;
  thread_local Impl::Scratch sc;
  struct ScratchGuard {
    Impl::Scratch& sc;
    ~ScratchGuard() {
      sc.cache.reset_if_oversized(kMaxScratchCacheSlots);
      sc.ids_store.clear();
      sc.frags.clear();
      sc.sanitized.clear();
      sc.occ.clear();
      sc.acc.clear();
      sc.coords.clear();
      sc.bit.clear();
      if (sc.off.capacity() > kMaxScratchVecCap) std::vector<uint32_t>().swap(sc.off);
      if (sc.cls.capacity() > kMaxScratchVecCap) std::vector<uint8_t>().swap(sc.cls);
      if (sc.ids_store.capacity() > kMaxScratchVecCap) std::vector<int32_t>().swap(sc.ids_store);
      if (sc.sanitized.capacity() > kMaxScratchStrCap) std::string().swap(sc.sanitized);
      if (sc.frags.capacity() > kMaxScratchFragsCap) std::vector<Impl::Frag>().swap(sc.frags);
      if (sc.occ.capacity() > kMaxScratchPartitionCap) std::vector<Impl::Occ>().swap(sc.occ);
      if (sc.acc.capacity() > kMaxScratchPartitionCap) std::vector<Impl::Occ>().swap(sc.acc);
      if (sc.coords.capacity() > kMaxScratchPartitionCap * 2) std::vector<uint32_t>().swap(sc.coords);
      if (sc.bit.capacity() > kMaxScratchPartitionCap * 2) std::vector<uint32_t>().swap(sc.bit);
    }
  } guard{sc};

  d_->partition(text, parse_special, sc);
  const bool use_cache = text.size() >= 512;
  if (use_cache) {
    const size_t target = std::clamp<size_t>(text.size() / 16, 64, 16384);
    sc.cache.ensure_capacity(target);
  }
  out.reserve(out.size() + text.size() / 3);
  for (const auto& f : sc.frags) {
    if (f.id >= 0) out.push_back(f.id);
    else d_->encode_raw(text.substr(f.off, f.len), out, sc, use_cache);
  }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special, bool add_bos) const {
  std::vector<int32_t> out;
  if (add_bos && d_->v.bos >= 0) out.push_back(d_->v.bos);
  encode_append(text, out, parse_special);
  return out;
}

std::vector<std::string> Tokenizer::pretokenize(std::string_view text) const {
  std::vector<std::string> out;
  Impl::Scratch sc;
  bool sanitized = false;
  d_->pretok(text, sc, sanitized, [&](std::string_view p) { out.emplace_back(p); });
  return out;
}

std::string_view Tokenizer::piece(int32_t id, bool special) const {
  if (id < 0 || (size_t)id >= d_->pieces.size()) return {};
  if (!special && d_->v.types[(size_t)id] == kTokControl) return {};
  return d_->pieces[(size_t)id];
}

std::string Tokenizer::decode(const int32_t* ids, size_t n, bool special) const {
  std::string s;
  for (size_t i = 0; i < n; i++) s += piece(ids[i], special);
  return s;
}

int32_t Tokenizer::find_token(std::string_view text) const {
  return d_->text_to_id.find(d_->v.tokens, text);
}
TokenType Tokenizer::type(int32_t id) const {
  if (id < 0 || (size_t)id >= d_->v.types.size()) return kTokUndefined;
  return (TokenType)d_->v.types[(size_t)id];
}
bool Tokenizer::is_eog(int32_t id) const { return id == d_->v.eos; }
int32_t Tokenizer::n_vocab() const { return (int32_t)d_->v.tokens.size(); }
int32_t Tokenizer::bos() const { return d_->v.bos; }
int32_t Tokenizer::eos() const { return d_->v.eos; }
bool Tokenizer::add_bos() const { return d_->v.add_bos; }
const std::string& Tokenizer::chat_template() const { return d_->v.chat_template; }
const std::string& Tokenizer::pre() const { return d_->v.pre; }

uint64_t Tokenizer::fingerprint() const {
  const VocabData& v = d_->v;
  uint64_t h = 14695981039346656037ull;
  auto upd = [&](const void* p, size_t n) {
    const auto* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; i++) {
      h ^= b[i];
      h *= 1099511628211ull;
    }
  };
  auto upd_u64 = [&](uint64_t x) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)(x >> (8 * i));
    upd(b, sizeof(b));
  };
  auto upd_str = [&](const std::string& s) {
    upd_u64(s.size());
    upd(s.data(), s.size());
  };
  upd("macseek-tokenizer-v1", 20);
  upd_str(v.model);
  upd_str(v.pre);
  upd_u64(v.tokens.size());
  for (const auto& tok : v.tokens) upd_str(tok);
  upd_u64(v.types.size());
  for (int32_t t : v.types) upd_u64((uint64_t)(uint32_t)t);
  upd_u64(v.merges.size());
  for (const auto& m : v.merges) upd_str(m);
  upd_u64((uint64_t)(uint32_t)v.bos);
  upd_u64((uint64_t)(uint32_t)v.eos);
  upd_u64((uint64_t)(uint32_t)v.pad);
  upd_u64(v.add_bos ? 1 : 0);
  upd_u64(v.add_eos ? 1 : 0);
  upd_str(v.chat_template);
  return h;
}

// ------------------------------------------------------------------------------------------------------------
// UTF-8 streaming
// ------------------------------------------------------------------------------------------------------------

// Strict decoder: returns length of a valid sequence at s[i], 0 if invalid, -1 if truncated (valid so far).
static int utf8_strict(const unsigned char* s, size_t n, size_t i) {
  unsigned char c = s[i];
  if (c < 0x80) return 1;
  int len;
  uint32_t lo = 0x80, hi = 0xBF;  // allowed range of the 2nd byte
  if (c >= 0xC2 && c <= 0xDF) len = 2;
  else if (c >= 0xE0 && c <= 0xEF) { len = 3; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
  else if (c >= 0xF0 && c <= 0xF4) { len = 4; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F; }
  else return 0;
  for (int k = 1; k < len; k++) {
    if (i + (size_t)k >= n) return -1;
    unsigned char x = s[i + (size_t)k];
    if (k == 1 ? (x < lo || x > hi) : ((x & 0xC0) != 0x80)) return 0;
  }
  return len;
}

size_t utf8_complete_prefix(std::string_view sv) {
  const unsigned char* s = (const unsigned char*)sv.data();
  size_t n = sv.size(), i = 0;
  while (i < n) {
    int l = utf8_strict(s, n, i);
    if (l < 0) return i;
    i += l == 0 ? 1 : (size_t)l;
  }
  return n;
}

std::string utf8_sanitize(std::string_view sv) {
  const unsigned char* s = (const unsigned char*)sv.data();
  size_t n = sv.size(), i = 0;
  std::string out;
  out.reserve(n);
  while (i < n) {
    int l = utf8_strict(s, n, i);
    if (l <= 0) { out += "\xEF\xBF\xBD"; i++; continue; }
    out.append(sv.data() + i, (size_t)l);
    i += (size_t)l;
  }
  return out;
}

std::string StreamDecoder::push(int32_t id) { return push_bytes(t_.piece(id, special_)); }

std::string StreamDecoder::push_bytes(std::string_view bytes) {
  pending_.append(bytes);
  size_t k = utf8_complete_prefix(pending_);
  std::string out = utf8_sanitize(std::string_view(pending_).substr(0, k));
  pending_.erase(0, k);
  return out;
}

std::string StreamDecoder::flush() {
  std::string out = utf8_sanitize(pending_);
  pending_.clear();
  return out;
}

std::string default_gguf_path() {
  const char* e = getenv("MACSEEK_GGUF");
  if (e && *e) return e;
  if (const char* m = getenv("MACSEEK_MODEL"); m && *m) return m;
  return ms::default_model_split1();
}

}  // namespace ms::tok
