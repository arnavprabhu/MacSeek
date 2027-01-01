#include "server/http.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <exception>
#include <limits>
#include <random>
#include <string_view>
#include <system_error>

#include "core/base64.hpp"
#include "model/ds41.hpp"
#include "tok/chat.hpp"
#include "tok/json.hpp"

namespace ms::server {

using json::Value;

// ---------------------------------------------------------------------------------------------------------------
// Echo backend
// ---------------------------------------------------------------------------------------------------------------

Finish EchoBackend::generate(const std::vector<int32_t>& prompt, const GenParams& p,
                             const std::function<bool(int32_t)>& emit) {
  const int32_t user = t_.find_token("<｜User｜>");
  const int32_t think = t_.find_token("<think>");
  const int32_t think_end = t_.find_token("</think>");
  std::vector<int32_t> out;
  if (!prompt.empty() && prompt.back() == think && think_end >= 0) out.push_back(think_end);
  size_t s = 0;
  for (size_t i = prompt.size(); i-- > 0;)
    if (prompt[i] == user) { s = i + 1; break; }
  for (size_t i = s; i < prompt.size() && !t_.is_control(prompt[i]); i++) out.push_back(prompt[i]);
  out.push_back(t_.eos());
  int n = 0;
  for (int32_t id : out) {
    if (p.max_tokens >= 0 && n >= p.max_tokens) return Finish::Length;
    if (!emit(id)) return Finish::Cancelled;
    n++;
    if (t_.is_eog(id)) return Finish::Stop;
  }
  return Finish::Stop;
}

// ---------------------------------------------------------------------------------------------------------------
// HTTP plumbing
// ---------------------------------------------------------------------------------------------------------------

namespace {

using SteadyClock = std::chrono::steady_clock;

int send_flags(bool nonblock) {
  int flags = 0;
#ifdef MSG_NOSIGNAL
  flags |= MSG_NOSIGNAL;
#endif
  if (nonblock) flags |= MSG_DONTWAIT;
  return flags;
}

int remaining_ms(SteadyClock::time_point deadline) {
  auto now = SteadyClock::now();
  if (now >= deadline) return 0;
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
  if (ms <= 0) return 1;
  return ms > 2147483647LL ? 2147483647 : (int)ms;
}

bool set_sock_timeout(int fd, int opt, int ms) {
  if (ms <= 0) return true;
  struct timeval tv{};
  tv.tv_sec = ms / 1000;
  tv.tv_usec = (ms % 1000) * 1000;
  return ::setsockopt(fd, SOL_SOCKET, opt, &tv, sizeof tv) == 0;
}

bool recv_chunk(int fd, std::string& buf, bool has_deadline, SteadyClock::time_point deadline, bool* timed_out) {
  *timed_out = false;
  char tmp[65536];
  while (true) {
    ssize_t k = ::recv(fd, tmp, sizeof tmp, has_deadline ? MSG_DONTWAIT : 0);
    if (k > 0) {
      buf.append(tmp, (size_t)k);
      return true;
    }
    if (k == 0) return false;
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      int rem = -1;
      if (has_deadline) {
        rem = remaining_ms(deadline);
        if (rem <= 0) {
          *timed_out = true;
          return false;
        }
      }
      struct pollfd pfd{};
      pfd.fd = fd;
      pfd.events = POLLIN;
      int rc = ::poll(&pfd, 1, rem);
      if (rc == 0) {
        *timed_out = true;
        return false;
      }
      if (rc < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (pfd.revents & POLLNVAL) return false;
      continue;
    }
    return false;
  }
}

}  // namespace

bool send_all(int fd, const void* p, size_t n, int timeout_ms) {
  const char* c = (const char*)p;
  const bool has_deadline = timeout_ms >= 0;
  const auto deadline = has_deadline ? SteadyClock::now() + std::chrono::milliseconds(timeout_ms) : SteadyClock::time_point{};
  const int flags = send_flags(has_deadline);
  while (n) {
    ssize_t k = ::send(fd, c, n, flags);
    if (k > 0) {
      c += k;
      n -= (size_t)k;
      continue;
    }
    if (k == 0) return false;
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      int rem = -1;
      if (has_deadline) {
        rem = remaining_ms(deadline);
        if (rem <= 0) return false;
      }
      struct pollfd pfd{};
      pfd.fd = fd;
      pfd.events = POLLOUT;
      int rc = ::poll(&pfd, 1, rem);
      if (rc == 0) return false;
      if (rc < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
      continue;
    }
    return false;
  }
  return true;
}
static bool send_str(int fd, const std::string& s, int timeout_ms = -1) {
  return send_all(fd, s.data(), s.size(), timeout_ms);
}

static std::string lower(std::string s) {
  for (char& c : s) c = (char)tolower((unsigned char)c);
  return s;
}
static bool is_tchar(unsigned char c) {
  if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) return true;
  switch (c) {
    case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
    case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
      return true;
    default:
      return false;
  }
}

static bool is_token(std::string_view s) {
  if (s.empty()) return false;
  for (unsigned char c : s) {
    if (!is_tchar(c)) return false;
  }
  return true;
}

static bool has_cr_lf_nul(std::string_view s) {
  for (char c : s) {
    if (c == '\r' || c == '\n' || c == '\0') return true;
  }
  return false;
}

static std::string_view trim_ows(std::string_view s) {
  size_t a = 0;
  while (a < s.size() && (s[a] == ' ' || s[a] == '\t')) a++;
  size_t b = s.size();
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) b--;
  return s.substr(a, b - a);
}

static bool parse_content_length(std::string_view s, size_t& out) {
  if (s.empty()) return false;
  constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
  size_t val = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    size_t d = (size_t)(c - '0');
    if (val > (kMaxSize - d) / 10) return false;
    val = val * 10 + d;
  }
  out = val;
  return true;
}

static bool iequals_ascii(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); i++) {
    unsigned char ca = (unsigned char)a[i];
    unsigned char cb = (unsigned char)b[i];
    if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
    if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
    if (ca != cb) return false;
  }
  return true;
}

static bool is_valid_port(std::string_view port) {
  if (port.empty() || port.size() > 5) return false;
  uint32_t val = 0;
  for (char c : port) {
    if (c < '0' || c > '9') return false;
    val = val * 10u + (uint32_t)(c - '0');
  }
  return val >= 1u && val <= 65535u;
}

static bool is_valid_authority(std::string_view authority) {
  if (authority.empty()) return false;
  // RFC 9110 §4.2.4: reject deprecated userinfo (user@host) in http/https authorities.
  if (authority.find('@') != std::string_view::npos) return false;

  if (authority.front() == '[') {
    const size_t close = authority.find(']');
    if (close == std::string_view::npos || close <= 1) return false;
    std::string_view ipv6 = authority.substr(1, close - 1);
    if (ipv6.size() >= 64) return false;
    char addr_buf[64];
    for (size_t i = 0; i < ipv6.size(); i++) {
      const char c = ipv6[i];
      const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                      (c >= 'A' && c <= 'F') || c == ':' || c == '.';
      if (!ok) return false;
      addr_buf[i] = c;
    }
    addr_buf[ipv6.size()] = '\0';
    struct in6_addr addr6{};
    if (::inet_pton(AF_INET6, addr_buf, &addr6) != 1) return false;
    std::string_view tail = authority.substr(close + 1);
    if (tail.empty()) return true;
    if (tail.front() != ':') return false;
    return is_valid_port(tail.substr(1));
  }

  if (authority.find('[') != std::string_view::npos || authority.find(']') != std::string_view::npos) {
    return false;
  }
  const size_t colon = authority.find(':');
  std::string_view host = (colon == std::string_view::npos) ? authority : authority.substr(0, colon);
  if (host.empty()) return false;
  for (unsigned char c : host) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_' || c == '~';
    if (!ok) return false;
  }
  if (colon != std::string_view::npos) {
    return is_valid_port(authority.substr(colon + 1));
  }
  return true;
}

static bool normalize_request_target(std::string_view target, std::string& path_out, std::string& query_out,
                                     std::string* authority_out = nullptr) {
  if (authority_out) authority_out->clear();
  if (target.empty()) return false;
  if (target == "*") {
    path_out.assign("*");
    query_out.clear();
    return true;
  }
  size_t qm = target.find('?');
  std::string_view raw_path = (qm == std::string_view::npos) ? target : target.substr(0, qm);
  std::string_view raw_query = (qm == std::string_view::npos) ? std::string_view{} : target.substr(qm + 1);
  if (raw_path.empty()) return false;
  if (raw_path[0] == '/') {
    path_out.assign(raw_path);
    query_out.assign(raw_query);
    return true;
  }
  size_t auth_start = 0;
  if (raw_path.size() >= 7 && iequals_ascii(raw_path.substr(0, 7), "http://")) {
    auth_start = 7;
  } else if (raw_path.size() >= 8 && iequals_ascii(raw_path.substr(0, 8), "https://")) {
    auth_start = 8;
  } else {
    return false;
  }
  std::string_view rest = raw_path.substr(auth_start);
  size_t slash = rest.find('/');
  std::string_view authority = (slash == std::string_view::npos) ? rest : rest.substr(0, slash);
  if (!is_valid_authority(authority)) return false;
  if (authority_out) authority_out->assign(authority);
  if (slash == std::string_view::npos) {
    path_out.assign("/");
  } else {
    path_out.assign(rest.substr(slash));
  }
  query_out.assign(raw_query);
  return true;
}

bool read_headers(int fd, std::string& buf, HttpRequest& rq, size_t& content_length, std::string* err,
                  int* http_status, size_t max_header_bytes, size_t max_header_count,
                  size_t max_request_line_bytes, ReadTimeouts timeouts, ReadError* err_kind) {
  if (http_status) *http_status = 0;
  if (err_kind) *err_kind = ReadError::None;
  content_length = 0;
  auto fail = [&](int code, ReadError kind, const char* msg) {
    if (http_status) *http_status = code;
    if (err_kind) *err_kind = kind;
    if (err) *err = msg;
    return false;
  };

  if (buf.empty() && timeouts.idle_ms >= 0) {
    bool timed_out = false;
    auto idle_deadline = SteadyClock::now() + std::chrono::milliseconds(timeouts.idle_ms);
    if (!recv_chunk(fd, buf, true, idle_deadline, &timed_out)) {
      return fail(0, timed_out ? ReadError::IdleTimeout : ReadError::Closed, "");
    }
  }

  const bool has_hdr_deadline = timeouts.header_ms >= 0;
  const auto hdr_deadline =
      has_hdr_deadline ? SteadyClock::now() + std::chrono::milliseconds(timeouts.header_ms) : SteadyClock::time_point{};
  size_t hdr_end;
  while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
    if (buf.size() > max_header_bytes && buf.size() - max_header_bytes > 3) {
      return fail(431, ReadError::TooLarge, "request header fields too large");
    }
    bool timed_out = false;
    if (!recv_chunk(fd, buf, has_hdr_deadline, hdr_deadline, &timed_out)) {
      if (timed_out) return fail(408, ReadError::Timeout, "request header timeout");
      if (buf.empty()) return fail(0, ReadError::Closed, "");
      return fail(400, ReadError::BadRequest, "connection closed in headers");
    }
  }
  if (hdr_end > max_header_bytes) {
    return fail(431, ReadError::TooLarge, "request header fields too large");
  }
  std::string_view head(buf.data(), hdr_end);
  size_t le = head.find("\r\n");
  std::string_view line = (le == std::string_view::npos) ? head : head.substr(0, le);
  if (line.size() > max_request_line_bytes) {
    return fail(431, ReadError::TooLarge, "request line too long");
  }
  if (has_cr_lf_nul(line)) {
    return fail(400, ReadError::BadRequest, "invalid character in request line");
  }
  rq = HttpRequest();
  size_t sp1 = line.find(' ');
  size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos ||
      line.find(' ', sp2 + 1) != std::string_view::npos) {
    return fail(400, ReadError::BadRequest, "bad request line");
  }
  std::string_view method = line.substr(0, sp1);
  std::string_view target = line.substr(sp1 + 1, sp2 - sp1 - 1);
  std::string_view version = line.substr(sp2 + 1);
  if (!is_token(method)) {
    return fail(400, ReadError::BadRequest, "invalid HTTP method");
  }
  if (target.empty()) {
    return fail(400, ReadError::BadRequest, "empty request target");
  }
  for (unsigned char c : target) {
    if (c <= 0x20 || c == 0x7f) return fail(400, ReadError::BadRequest, "invalid request target");
  }
  if (version != "HTTP/1.1" && version != "HTTP/1.0") {
    return fail(400, ReadError::BadRequest, "unsupported HTTP version");
  }
  rq.method.assign(method);
  rq.version.assign(version);
  std::string target_authority;
  if (!normalize_request_target(target, rq.path, rq.query, &target_authority)) {
    return fail(400, ReadError::BadRequest, "invalid request target");
  }

  size_t pos = (le == std::string_view::npos) ? head.size() : le + 2;
  size_t header_count = 0;
  int cl_count = 0;
  int te_count = 0;
  int host_count = 0;
  int origin_count = 0;
  int auth_count = 0;
  std::string cl_val;
  std::string te_val;
  while (pos < head.size()) {
    size_t e = head.find("\r\n", pos);
    if (e == std::string_view::npos) e = head.size();
    std::string_view h = head.substr(pos, e - pos);
    pos = (e == head.size()) ? head.size() : e + 2;
    if (++header_count > max_header_count) {
      return fail(431, ReadError::TooLarge, "too many request headers");
    }
    if (has_cr_lf_nul(h)) {
      return fail(400, ReadError::BadRequest, "invalid character in header");
    }
    size_t c = h.find(':');
    if (c == std::string_view::npos) {
      return fail(400, ReadError::BadRequest, "malformed header line");
    }
    std::string_view raw_name = h.substr(0, c);
    if (!is_token(raw_name)) {
      return fail(400, ReadError::BadRequest, "invalid header name");
    }
    std::string name = lower(std::string(raw_name));
    std::string val(trim_ows(h.substr(c + 1)));
    if (name == "content-length") {
      cl_count++;
      cl_val = val;
    } else if (name == "transfer-encoding") {
      te_count++;
      te_val = val;
    } else if (name == "host") {
      host_count++;
    } else if (name == "origin") {
      origin_count++;
    } else if (name == "authorization") {
      auth_count++;
    }
    if (name == "connection") {
      auto it = rq.headers.find(name);
      if (it == rq.headers.end()) {
        rq.headers.emplace(std::move(name), std::move(val));
      } else if (!val.empty()) {
        if (!it->second.empty()) it->second += ", ";
        it->second += val;
      }
    } else {
      rq.headers[std::move(name)] = std::move(val);
    }
  }
  if (host_count > 1) {
    return fail(400, ReadError::BadRequest, "duplicate Host header");
  }
  if (origin_count > 1) {
    return fail(400, ReadError::BadRequest, "duplicate Origin header");
  }
  if (auth_count > 1) {
    return fail(400, ReadError::BadRequest, "duplicate Authorization header");
  }
  if (cl_count > 1) {
    return fail(400, ReadError::BadRequest, "duplicate Content-Length header");
  }
  if (te_count > 1) {
    return fail(400, ReadError::BadRequest, "duplicate Transfer-Encoding header");
  }
  if (cl_count > 0 && te_count > 0) {
    return fail(400, ReadError::BadRequest, "both Content-Length and Transfer-Encoding present");
  }
  if (te_count == 1) {
    if (rq.version == "HTTP/1.0") {
      return fail(400, ReadError::BadRequest, "Transfer-Encoding not allowed in HTTP/1.0");
    }
    if (te_val.empty()) {
      return fail(400, ReadError::BadRequest, "invalid Transfer-Encoding");
    }
    if (iequals_ascii(te_val, "chunked")) {
      rq.chunked = true;
    } else {
      return fail(501, ReadError::BadRequest, "Transfer-Encoding not supported");
    }
  }
  size_t clen = 0;
  if (cl_count == 1) {
    if (!parse_content_length(cl_val, clen)) {
      return fail(400, ReadError::BadRequest, "invalid Content-Length");
    }
  }
  if (rq.version == "HTTP/1.1" && host_count == 0) {
    return fail(400, ReadError::BadRequest, "missing Host header");
  }
  // RFC 9112 §3.2.2: when an absolute-form request-target is received, ignore the received
  // Host header (if any) and use the validated authority from the request-target instead.
  if (!target_authority.empty()) {
    rq.headers["host"] = std::move(target_authority);
  }
  buf.erase(0, hdr_end + 4);
  content_length = clen;
  return true;
}

static bool is_valid_quoted_char(unsigned char c) {
  return c == '\t' || (c >= 0x20 && c != 0x7F);
}

static bool parse_chunk_size_line(std::string_view line, size_t& size_out, bool& overflow_out) {
  overflow_out = false;
  if (line.empty() || has_cr_lf_nul(line)) return false;
  size_t i = 0;
  size_t val = 0;
  constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
  while (i < line.size()) {
    const unsigned char c = static_cast<unsigned char>(line[i]);
    size_t digit = 0;
    if (c >= '0' && c <= '9') digit = static_cast<size_t>(c - '0');
    else if (c >= 'a' && c <= 'f') digit = 10u + static_cast<size_t>(c - 'a');
    else if (c >= 'A' && c <= 'F') digit = 10u + static_cast<size_t>(c - 'A');
    else break;
    if (val > (kMaxSize - digit) / 16u) {
      overflow_out = true;
      val = kMaxSize;
    } else {
      val = val * 16u + digit;
    }
    i++;
  }
  if (i == 0) return false;

  auto skip_bws = [&]() {
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) i++;
  };

  // RFC 9112 §7.1.1:
  //   chunk-ext      = *( BWS ";" BWS chunk-ext-name [ BWS "=" BWS chunk-ext-val ] )
  //   chunk-ext-name = token
  //   chunk-ext-val  = token / quoted-string
  // Bare trailing whitespace with no following ';' is not permitted.
  while (i < line.size()) {
    skip_bws();
    if (i >= line.size() || line[i] != ';') return false;
    i++;  // consume ';'
    skip_bws();

    const size_t name_start = i;
    while (i < line.size() && is_tchar(static_cast<unsigned char>(line[i]))) i++;
    if (i == name_start) return false;

    const size_t after_name = i;
    skip_bws();
    if (i == line.size()) {
      if (i > after_name) return false;
      break;
    }
    if (line[i] == ';') continue;
    if (line[i] != '=') return false;
    i++;  // consume '='
    skip_bws();
    if (i >= line.size()) return false;

    if (line[i] == '"') {
      // RFC 9110 §5.6.4: quoted-string = DQUOTE *( qdtext / quoted-pair ) DQUOTE
      i++;  // consume opening '"'
      bool closed = false;
      while (i < line.size()) {
        const unsigned char c = static_cast<unsigned char>(line[i]);
        if (c == '"') {
          i++;  // consume closing '"'
          closed = true;
          break;
        }
        if (c == '\\') {
          i++;
          if (i >= line.size()) return false;
          const unsigned char esc = static_cast<unsigned char>(line[i]);
          if (!is_valid_quoted_char(esc)) return false;
          i++;
          continue;
        }
        if (!is_valid_quoted_char(c)) return false;
        i++;
      }
      if (!closed) return false;
    } else {
      const size_t val_start = i;
      while (i < line.size() && is_tchar(static_cast<unsigned char>(line[i]))) i++;
      if (i == val_start) return false;
    }
  }

  size_out = val;
  return true;
}

bool read_body(int fd, std::string& buf, HttpRequest& rq, size_t content_length, size_t max_body,
               std::string* err, int* http_status, ReadTimeouts timeouts, ReadError* err_kind) {
  if (http_status) *http_status = 0;
  if (err_kind) *err_kind = ReadError::None;
  auto fail = [&](int code, ReadError kind, const char* msg) {
    if (http_status) *http_status = code;
    if (err_kind) *err_kind = kind;
    if (err) *err = msg;
    return false;
  };

  const bool has_body_deadline = timeouts.body_ms >= 0;
  const auto body_deadline =
      has_body_deadline ? SteadyClock::now() + std::chrono::milliseconds(timeouts.body_ms) : SteadyClock::time_point{};

  if (rq.chunked) {
    constexpr size_t kMaxChunkLineBytes = 8u << 10;
    constexpr size_t kMaxTrailerBytes = 64u << 10;
    constexpr size_t kMaxTrailerCount = 128;
    constexpr size_t kMaxStepReserve = 1u << 20;

    size_t cursor = 0;
    auto compact_if_needed = [&]() {
      if (cursor == buf.size()) {
        buf.clear();
        cursor = 0;
      } else if (cursor >= kMaxRetainedBuf) {
        buf.erase(0, cursor);
        cursor = 0;
      }
    };
    auto ensure_bytes = [&](size_t need) -> bool {
      while (buf.size() - cursor < need) {
        if (cursor > 0 && cursor >= kMaxRetainedBuf) {
          buf.erase(0, cursor);
          cursor = 0;
        }
        bool timed_out = false;
        if (!recv_chunk(fd, buf, has_body_deadline, body_deadline, &timed_out)) {
          if (timed_out) return fail(408, ReadError::Timeout, "request body timeout");
          return fail(400, ReadError::BadRequest, "connection closed in chunked body");
        }
      }
      return true;
    };
    auto read_crlf_line = [&](size_t max_line_len, int too_long_status, ReadError too_long_kind,
                              const char* too_long_msg, std::string& line_out) -> bool {
      for (;;) {
        const size_t avail = buf.size() - cursor;
        const size_t search_len = std::min(avail, max_line_len + 2);
        const size_t crlf = std::string_view(buf.data() + cursor, search_len).find("\r\n");
        if (crlf != std::string_view::npos) {
          if (crlf > max_line_len) {
            return fail(too_long_status, too_long_kind, too_long_msg);
          }
          line_out.assign(buf.data() + cursor, crlf);
          cursor += crlf + 2;
          compact_if_needed();
          return true;
        }
        if (avail > max_line_len + 1) {
          return fail(too_long_status, too_long_kind, too_long_msg);
        }
        if (cursor > 0 && cursor >= kMaxRetainedBuf) {
          buf.erase(0, cursor);
          cursor = 0;
        }
        bool timed_out = false;
        if (!recv_chunk(fd, buf, has_body_deadline, body_deadline, &timed_out)) {
          if (timed_out) return fail(408, ReadError::Timeout, "request body timeout");
          return fail(400, ReadError::BadRequest, "connection closed in chunked body");
        }
      }
    };

    rq.body.clear();
    std::string line;
    size_t chunk_overhead_bytes = 0;
    size_t chunk_count = 0;
    for (;;) {
      if (!read_crlf_line(kMaxChunkLineBytes, 400, ReadError::BadRequest, "chunk header line too long", line)) {
        return false;
      }
      size_t chunk_size = 0;
      bool overflow = false;
      if (!parse_chunk_size_line(line, chunk_size, overflow)) {
        return fail(400, ReadError::BadRequest, "invalid chunk size");
      }
      chunk_overhead_bytes += line.size() + 2;
      if (chunk_overhead_bytes > kMaxChunkOverheadBytes) {
        return fail(413, ReadError::TooLarge, "chunked framing overhead too large");
      }
      if (chunk_size == 0 && !overflow) {
        break;
      }
      if (++chunk_count > kMaxChunkCount) {
        return fail(413, ReadError::TooLarge, "too many chunks");
      }
      if (overflow || chunk_size > max_body || rq.body.size() > max_body - chunk_size ||
          chunk_size > rq.body.max_size() - rq.body.size()) {
        return fail(413, ReadError::TooLarge, "body too large");
      }
      const size_t grow = std::min(chunk_size, kMaxStepReserve);
      if (rq.body.capacity() < rq.body.size() + grow) {
        rq.body.reserve(rq.body.size() + grow);
      }
      size_t rem = chunk_size;
      while (rem > 0) {
        size_t avail = buf.size() - cursor;
        if (avail == 0) {
          buf.clear();
          cursor = 0;
          bool timed_out = false;
          if (!recv_chunk(fd, buf, has_body_deadline, body_deadline, &timed_out)) {
            if (timed_out) return fail(408, ReadError::Timeout, "request body timeout");
            return fail(400, ReadError::BadRequest, "connection closed in chunked body");
          }
          avail = buf.size();
        }
        const size_t take = std::min(rem, avail);
        rq.body.append(buf.data() + cursor, take);
        cursor += take;
        rem -= take;
        compact_if_needed();
      }
      if (!ensure_bytes(2)) return false;
      if (buf[cursor] != '\r' || buf[cursor + 1] != '\n') {
        return fail(400, ReadError::BadRequest, "malformed chunk terminator");
      }
      cursor += 2;
      chunk_overhead_bytes += 2;
      if (chunk_overhead_bytes > kMaxChunkOverheadBytes) {
        return fail(413, ReadError::TooLarge, "chunked framing overhead too large");
      }
      compact_if_needed();
    }

    size_t trailer_bytes = 0;
    size_t trailer_count = 0;
    for (;;) {
      const size_t rem_budget = kMaxTrailerBytes > trailer_bytes ? (kMaxTrailerBytes - trailer_bytes) : 0;
      if (!read_crlf_line(rem_budget, 431, ReadError::TooLarge, "trailer section too large", line)) {
        return false;
      }
      if (line.empty()) break;
      if (++trailer_count > kMaxTrailerCount) {
        return fail(431, ReadError::TooLarge, "too many trailer fields");
      }
      trailer_bytes += line.size() + 2;
      if (trailer_bytes > kMaxTrailerBytes) {
        return fail(431, ReadError::TooLarge, "trailer section too large");
      }
      if (has_cr_lf_nul(line)) {
        return fail(400, ReadError::BadRequest, "invalid character in trailer");
      }
      const size_t colon = line.find(':');
      if (colon == std::string::npos || !is_token(std::string_view(line.data(), colon))) {
        return fail(400, ReadError::BadRequest, "malformed trailer header");
      }
    }

    if (cursor > 0) {
      buf.erase(0, cursor);
    }
    if (buf.empty() && buf.capacity() > kMaxRetainedBuf) {
      std::string().swap(buf);
    } else if (buf.capacity() > kMaxRetainedBuf && buf.size() <= kMaxRetainedBuf) {
      std::string compacted(buf.data(), buf.size());
      buf.swap(compacted);
    }
    return true;
  }

  if (content_length > max_body || content_length > buf.max_size()) {
    return fail(413, ReadError::TooLarge, "body too large");
  }
  if (content_length == 0) {
    rq.body.clear();
    if (buf.empty() && buf.capacity() > kMaxRetainedBuf) {
      std::string().swap(buf);
    }
    return true;
  }
  while (buf.size() < content_length) {
    bool timed_out = false;
    if (!recv_chunk(fd, buf, has_body_deadline, body_deadline, &timed_out)) {
      if (timed_out) return fail(408, ReadError::Timeout, "request body timeout");
      return fail(400, ReadError::BadRequest, "connection closed in body");
    }
  }

  if (buf.size() == content_length) {
    rq.body = std::move(buf);
    std::string().swap(buf);
  } else {
    rq.body.assign(buf, 0, content_length);
    buf.erase(0, content_length);
    if (buf.capacity() > kMaxRetainedBuf && buf.size() <= kMaxRetainedBuf) {
      std::string compacted(buf.data(), buf.size());
      buf.swap(compacted);
    }
  }
  return true;
}

bool read_request(int fd, std::string& buf, HttpRequest& rq, size_t max_body, std::string* err,
                  int* http_status, size_t max_header_bytes, size_t max_header_count,
                  size_t max_request_line_bytes, ReadTimeouts timeouts, ReadError* err_kind) {
  size_t content_length = 0;
  if (!read_headers(fd, buf, rq, content_length, err, http_status, max_header_bytes,
                    max_header_count, max_request_line_bytes, timeouts, err_kind)) {
    return false;
  }
  return read_body(fd, buf, rq, content_length, max_body, err, http_status, timeouts, err_kind);
}

bool constant_time_equals(std::string_view a, std::string_view b) {
  const size_t max_len = std::max(a.size(), b.size());
  volatile unsigned char diff = (a.size() != b.size()) ? 1u : 0u;
  for (size_t i = 0; i < max_len; i++) {
    const unsigned char ca = i < a.size() ? static_cast<unsigned char>(a[i]) : 0u;
    const unsigned char cb = i < b.size() ? static_cast<unsigned char>(b[i]) : 0u;
    diff = static_cast<unsigned char>(diff | (ca ^ cb));
  }
  return diff == 0;
}

void append_cors_origins(std::vector<std::string>& out, std::string_view raw) {
  size_t pos = 0;
  while (pos <= raw.size()) {
    size_t comma = raw.find(',', pos);
    std::string_view item = comma == std::string_view::npos ? raw.substr(pos) : raw.substr(pos, comma - pos);
    size_t a = item.find_first_not_of(" \t\r\n");
    if (a != std::string_view::npos) {
      size_t b = item.find_last_not_of(" \t\r\n");
      out.emplace_back(item.substr(a, b - a + 1));
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
}

void append_allowed_hosts(std::vector<std::string>& out, std::string_view raw) {
  append_cors_origins(out, raw);
}

static bool origin_allowed(const std::string& origin, const std::vector<std::string>& allowlist) {
  if (origin.empty() || origin == "*") return false;
  if (origin.find('\r') != std::string::npos || origin.find('\n') != std::string::npos) return false;
  for (const auto& allowed : allowlist) {
    if (!allowed.empty() && allowed != "*" && allowed == origin) return true;
  }
  return false;
}

static std::string sanitize_cors_request_headers(std::string_view raw) {
  constexpr size_t kMaxInputBytes = 4096;
  constexpr size_t kMaxTokenBytes = 128;
  constexpr size_t kMaxTokenCount = 32;
  constexpr size_t kMaxOutputBytes = 1024;
  if (raw.empty() || raw.size() > kMaxInputBytes || has_cr_lf_nul(raw)) return {};

  std::unordered_set<std::string> seen;
  std::string out;
  size_t count = 0;
  size_t pos = 0;
  while (pos <= raw.size()) {
    size_t comma = raw.find(',', pos);
    std::string_view item =
        comma == std::string_view::npos ? raw.substr(pos) : raw.substr(pos, comma - pos);
    std::string_view tok = trim_ows(item);
    if (!tok.empty() && tok.size() <= kMaxTokenBytes && is_token(tok) &&
        tok.find('*') == std::string_view::npos) {
      std::string key = lower(std::string(tok));
      if (seen.insert(std::move(key)).second) {
        size_t add_len = (out.empty() ? 0 : 2) + tok.size();
        if (count >= kMaxTokenCount || out.size() + add_len > kMaxOutputBytes) break;
        if (!out.empty()) out += ", ";
        out.append(tok.data(), tok.size());
        count++;
      }
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return out;
}

static std::string cors_headers(const std::string& origin, const std::vector<std::string>& allowlist,
                                bool is_preflight, std::string_view req_headers = {}) {
  std::string h;
  if (origin_allowed(origin, allowlist)) {
    h += "Access-Control-Allow-Origin: " + origin + "\r\n";
    if (is_preflight) {
      h += "Vary: Origin, Access-Control-Request-Headers\r\n";
      h += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
      std::string allow_headers = sanitize_cors_request_headers(req_headers);
      if (allow_headers.empty()) allow_headers = "Authorization, Content-Type";
      h += "Access-Control-Allow-Headers: " + allow_headers + "\r\n";
    } else {
      h += "Vary: Origin\r\n";
    }
  } else if (!allowlist.empty()) {
    h += "Vary: Origin\r\n";
  }
  return h;
}

static bool is_wildcard_host(std::string_view host) {
  return host == "0.0.0.0" || host == "::" || host == "[::]";
}

static bool parse_host_port(std::string_view raw, std::string& host_lower, bool& has_port, int& port_out) {
  std::string_view s = trim_ows(raw);
  if (s.empty()) return false;
  for (unsigned char c : s) {
    if (c <= 0x20 || c == 0x7f || c == '/' || c == '@' || c == '?' || c == '#') return false;
  }
  std::string_view host_part;
  std::string_view port_part;
  has_port = false;
  port_out = 0;
  if (s.front() == '[') {
    size_t rb = s.find(']');
    if (rb == std::string_view::npos || rb == 1) return false;
    host_part = s.substr(0, rb + 1);
    std::string_view rem = s.substr(rb + 1);
    if (!rem.empty()) {
      if (rem.front() != ':' || rem.size() == 1) return false;
      has_port = true;
      port_part = rem.substr(1);
    }
  } else {
    size_t colon = s.find(':');
    if (colon != std::string_view::npos) {
      if (s.find(':', colon + 1) != std::string_view::npos) return false;
      host_part = s.substr(0, colon);
      port_part = s.substr(colon + 1);
      if (port_part.empty()) return false;
      has_port = true;
    } else {
      host_part = s;
    }
  }
  if (host_part.empty()) return false;
  if (has_port) {
    int p = 0;
    for (char c : port_part) {
      if (c < '0' || c > '9') return false;
      p = p * 10 + (c - '0');
      if (p > 65535) return false;
    }
    if (p <= 0) return false;
    port_out = p;
  }
  host_lower = lower(std::string(host_part));
  return true;
}

static bool host_allowed(std::string_view host_hdr, bool loopback, const std::string& bound_host, int port,
                         const std::vector<std::string>& allowed_hosts) {
  std::string req_host;
  bool req_has_port = false;
  int req_port = 0;
  if (!parse_host_port(host_hdr, req_host, req_has_port, req_port)) return false;

  const bool port_matches = !req_has_port || req_port == port;
  if (loopback && port_matches) {
    if (req_host == "localhost" || req_host == "127.0.0.1" || req_host == "[::1]") return true;
    if (!bound_host.empty() && req_host == lower(bound_host)) return true;
  }
  if (!loopback && !bound_host.empty() && !is_wildcard_host(bound_host) && port_matches &&
      req_host == lower(bound_host)) {
    return true;
  }
  for (const auto& entry : allowed_hosts) {
    std::string e_host;
    bool e_has_port = false;
    int e_port = 0;
    if (!parse_host_port(entry, e_host, e_has_port, e_port)) continue;
    if (req_host != e_host) continue;
    if (e_has_port) {
      if (req_has_port && req_port == e_port) return true;
    } else if (port_matches) {
      return true;
    }
  }
  return false;
}

static bool parse_origin_authority(std::string_view origin, std::string& scheme_lower,
                                   std::string& host_lower, bool& has_port, int& port_out) {
  size_t sep = origin.find("://");
  if (sep == std::string_view::npos) return false;
  scheme_lower = lower(std::string(origin.substr(0, sep)));
  if (scheme_lower != "http" && scheme_lower != "https") return false;
  return parse_host_port(origin.substr(sep + 3), host_lower, has_port, port_out);
}

static bool request_origin_allowed(const HttpRequest& rq, const std::string& bound_host, int port,
                                   const std::vector<std::string>& cors_origins) {
  auto it = rq.headers.find("origin");
  if (it == rq.headers.end()) return true;
  const std::string& origin = it->second;
  if (origin.empty()) return false;
  if (origin_allowed(origin, cors_origins)) return true;

  std::string orig_scheme, orig_host;
  bool orig_has_port = false;
  int orig_port = 0;
  if (!parse_origin_authority(origin, orig_scheme, orig_host, orig_has_port, orig_port)) {
    return false;
  }
  const int orig_eff_port = orig_has_port ? orig_port : (orig_scheme == "https" ? 443 : 80);

  if (orig_scheme == "http" && orig_eff_port == port) {
    if (orig_host == "localhost" || orig_host == "127.0.0.1" || orig_host == "[::1]") return true;
    if (!bound_host.empty() && !is_wildcard_host(bound_host) && orig_host == lower(bound_host)) return true;
  }

  // Allow browser same-origin requests whose Origin authority matches the validated Host header
  // (covers wildcard LAN bindings like 0.0.0.0 as well as --allowed-hosts reverse proxies).
  std::string req_host;
  bool req_has_port = false;
  int req_port = 0;
  if (parse_host_port(rq.header("host"), req_host, req_has_port, req_port) && orig_host == req_host) {
    if (req_has_port) {
      if (orig_eff_port == req_port) return true;
    } else {
      if (!orig_has_port || orig_port == port) return true;
    }
  }
  return false;
}

static bool is_json_content_type(std::string_view ct) {
  size_t semi = ct.find(';');
  std::string_view media = trim_ows(semi == std::string_view::npos ? ct : ct.substr(0, semi));
  return lower(std::string(media)) == "application/json";
}

constexpr const char* kBaselineSecurityHeaders =
    "X-Content-Type-Options: nosniff\r\n"
    "X-Frame-Options: DENY\r\n"
    "Referrer-Policy: no-referrer\r\n";

constexpr const char* kApiCspHeader =
    "Content-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\n";

constexpr const char* kUiCspHeader =
    "Content-Security-Policy: default-src 'self'; script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'\r\n";

static const char* status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 413: return "Payload Too Large";
    case 415: return "Unsupported Media Type";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    default: return "Error";
  }
}

static bool send_response(int fd, int code, const std::string& body, bool keep_alive,
                          const std::string& cors_hdrs = "", int timeout_ms = -1,
                          const std::string& extra_hdrs = "",
                          const char* ctype = "application/json",
                          bool send_body = true,
                          const char* csp_hdr = kApiCspHeader) {
  std::string h = "HTTP/1.1 " + std::to_string(code) + " " + status_text(code) + "\r\n";
  h += std::string("Content-Type: ") + ctype + "\r\n";
  h += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  h += kBaselineSecurityHeaders;
  if (csp_hdr && *csp_hdr) h += csp_hdr;
  h += "Cache-Control: no-store\r\n";
  h += cors_hdrs;
  h += extra_hdrs;
  h += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
  h += "\r\n";
  if (!send_str(fd, h, timeout_ms)) return false;
  return !send_body || send_str(fd, body, timeout_ms);
}

static std::string error_json(const std::string& msg, const char* type = "invalid_request_error",
                              const std::string& code = "") {
  Value e = Value::object(), inner = Value::object();
  inner.set("message", Value(msg));
  inner.set("type", Value(type));
  if (!code.empty()) inner.set("code", Value(code));
  e.set("error", std::move(inner));
  return e.dump();
}

static std::string format_gen_error(const GenError& ge, int& status) {
  status = (ge.http_status >= 400 && ge.http_status < 600) ? ge.http_status : 500;
  const char* type = !ge.type.empty()
                         ? ge.type.c_str()
                         : (status >= 400 && status < 500 ? "invalid_request_error" : "server_error");
  const std::string msg = !ge.message.empty() ? ge.message : "generation failed";
  return error_json(msg, type, ge.code);
}

static int effective_sse_timeout_ms(const ServerConfig& cfg) {
  if (cfg.sse_write_timeout_ms > 0 && cfg.send_timeout_ms > 0)
    return std::min(cfg.sse_write_timeout_ms, cfg.send_timeout_ms);
  if (cfg.sse_write_timeout_ms > 0) return cfg.sse_write_timeout_ms;
  if (cfg.send_timeout_ms > 0) return cfg.send_timeout_ms;
  return -1;
}

// Asynchronous bounded SSE writer over HTTP/1.1 chunked transfer encoding (or unchunked HTTP/1.0).
// Producers enqueue formatted frames in O(1) without blocking on ::send(); a per-request writer thread
// drains frames via send_all() with the configured SSE write deadline. Queue overflow or socket write error/timeout
// sets `failed_` immediately so the generation loop can cancel and release `gen_mu_`. ~SseWriter() always joins
// the writer thread before `fd` closes.
class SseWriter {
 public:
  SseWriter(int fd, size_t max_queued_chunks, size_t max_queued_bytes, int timeout_ms = -1,
            int keepalive_ms = 10000)
      : fd_(fd),
        max_chunks_(max_queued_chunks),
        max_bytes_(max_queued_bytes),
        timeout_ms_(timeout_ms),
        keepalive_ms_(keepalive_ms) {}
  SseWriter(const SseWriter&) = delete;
  SseWriter& operator=(const SseWriter&) = delete;
  ~SseWriter() {
    if (writer_thr_.joinable()) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        abort_ = true;
        q_.clear();
        queued_bytes_ = 0;
      }
      cv_.notify_one();
      writer_thr_.join();
    }
  }

  bool ok() const { return !failed_.load(std::memory_order_acquire); }

  bool begin(bool keep_alive, const std::string& cors_hdrs = "", bool chunked = true) {
    chunked_ = chunked;
    if (!chunked_) keep_alive = false;
    std::string h =
        std::string(chunked_ ? "HTTP/1.1 200 OK\r\n" : "HTTP/1.0 200 OK\r\n") +
        "Content-Type: text/event-stream\r\nCache-Control: no-cache, no-store\r\n" +
        std::string(kBaselineSecurityHeaders) + kApiCspHeader +
        cors_hdrs;
    if (chunked_) h += "Transfer-Encoding: chunked\r\n";
    h += keep_alive ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n";
    try {
      writer_thr_ = std::thread([this] { writer_loop(); });
    } catch (const std::system_error& e) {
      fprintf(stderr, "macseek: failed to start SSE writer thread: %s\n", e.what());
      failed_.store(true, std::memory_order_release);
      return false;
    }
    if (!send_str(fd_, h, timeout_ms_)) {
      failed_.store(true, std::memory_order_release);
      {
        std::lock_guard<std::mutex> lk(mu_);
        abort_ = true;
      }
      cv_.notify_one();
      return false;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      started_ = true;
    }
    cv_.notify_one();
    return true;
  }

  bool chunk(const std::string& data) {
    if (!ok()) return false;
    return enqueue(chunked_ ? chunked(data) : data);
  }

  static std::string chunked(const std::string& data) {
    char len[32];
    int n = snprintf(len, sizeof len, "%zx\r\n", data.size());
    std::string frame;
    frame.reserve((size_t)n + data.size() + 2);
    frame.append(len, (size_t)n);
    frame.append(data);
    frame.append("\r\n", 2);
    return frame;
  }

  bool event(const std::string& json) { return chunk("data: " + json + "\n\n"); }

  bool end() {
    if (ok()) {
      if (chunk("data: [DONE]\n\n") && chunked_) enqueue("0\r\n\r\n");
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      eof_ = true;
    }
    cv_.notify_one();
    if (writer_thr_.joinable()) writer_thr_.join();
    return ok();
  }

 private:
  bool enqueue(std::string frame) {
    if (!ok()) return false;
    bool overflow = false;
    {
      std::unique_lock<std::mutex> lk(mu_);
      auto has_space = [&] {
        if (failed_.load(std::memory_order_relaxed) || eof_ || abort_) return true;
        bool chunks_ok = (max_chunks_ == 0 || q_.size() < max_chunks_);
        bool bytes_ok = (max_bytes_ == 0 || q_.empty() || queued_bytes_ + frame.size() <= max_bytes_);
        return chunks_ok && bytes_ok;
      };
      if (!has_space()) {
        cv_.wait_for(lk, std::chrono::milliseconds(kBackpressureMs), has_space);
      }
      if (failed_.load(std::memory_order_relaxed) || eof_ || abort_) return false;
      if ((max_chunks_ > 0 && q_.size() >= max_chunks_) ||
          (max_bytes_ > 0 && !q_.empty() && queued_bytes_ + frame.size() > max_bytes_)) {
        overflow = true;
        failed_.store(true, std::memory_order_release);
        abort_ = true;
        q_.clear();
        queued_bytes_ = 0;
      } else {
        queued_bytes_ += frame.size();
        q_.push_back(std::move(frame));
      }
    }
    if (overflow) ::shutdown(fd_, SHUT_RDWR);
    cv_.notify_all();
    return !overflow;
  }

  void writer_loop() {
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return abort_ || started_; });
      if (abort_) return;
    }
    const auto ka_interval = std::chrono::milliseconds(keepalive_ms_);
    auto last_send = std::chrono::steady_clock::now();
    while (true) {
      std::string payload;
      bool keepalive = false;
      {
        std::unique_lock<std::mutex> lk(mu_);
        auto wake = [&] { return abort_ || !q_.empty() || eof_; };
        // Sleep until work arrives or the keepalive deadline expires during silent stretches (prefill / tool calls).
        if (keepalive_ms_ > 0) {
          cv_.wait_until(lk, last_send + ka_interval, wake);
        } else {
          cv_.wait(lk, wake);
        }
        if (abort_) return;
        if (q_.empty()) {
          if (eof_) return;
          if (keepalive_ms_ > 0 && std::chrono::steady_clock::now() - last_send >= ka_interval) {
            keepalive = true;
          } else {
            continue;
          }
        } else {
          payload = std::move(q_.front());
          q_.pop_front();
          queued_bytes_ -= payload.size();
          constexpr size_t kMaxBatchBytes = 64u << 10;
          while (!q_.empty() && payload.size() + q_.front().size() <= kMaxBatchBytes) {
            payload += q_.front();
            queued_bytes_ -= q_.front().size();
            q_.pop_front();
          }
        }
      }
      if (!keepalive) cv_.notify_all();
      if (keepalive) payload = chunked_ ? chunked(": keepalive\n\n") : ": keepalive\n\n";
      if (!send_all(fd_, payload.data(), payload.size(), timeout_ms_)) {
        failed_.store(true, std::memory_order_release);
        {
          std::lock_guard<std::mutex> lk(mu_);
          abort_ = true;
          q_.clear();
          queued_bytes_ = 0;
        }
        cv_.notify_all();
        return;
      }
      last_send = std::chrono::steady_clock::now();
    }
  }

  static constexpr int kBackpressureMs = 200;
  int fd_;
  size_t max_chunks_;
  size_t max_bytes_;
  int timeout_ms_;
  int keepalive_ms_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::string> q_;
  size_t queued_bytes_ = 0;
  bool started_ = false;
  bool eof_ = false;
  bool abort_ = false;
  bool chunked_ = true;
  std::atomic<bool> failed_{false};
  std::thread writer_thr_;
};

// ---------------------------------------------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------------------------------------------

namespace {

uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

std::string make_instance_nonce() {
  static std::atomic<uint64_t> instance_counter{0};
  const uint64_t seq = instance_counter.fetch_add(1, std::memory_order_relaxed) + 1;
  const uint64_t t_sys =
      static_cast<uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
  const uint64_t t_steady =
      static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  const uint64_t pid = static_cast<uint64_t>(::getpid());

  uint64_t r0 = 0;
  uint64_t r1 = 0;
  try {
    std::random_device rd;
    r0 = static_cast<uint64_t>(rd());
    r1 = static_cast<uint64_t>(rd());
  } catch (...) {
    // Fall back to clock, PID, and process-wide atomic counter entropy if random_device throws.
  }

  uint64_t h = splitmix64(t_sys);
  h = splitmix64(h ^ t_steady);
  h = splitmix64(h ^ pid);
  h = splitmix64(h ^ seq);
  h = splitmix64(h ^ ((r0 << 32) ^ r1));

  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(16, '0');
  for (int i = 15; i >= 0; --i) {
    out[static_cast<size_t>(i)] = kHex[h & 0xfU];
    h >>= 4;
  }
  return out;
}

}  // namespace

Server::Server(const tok::Tokenizer& t, Backend& b, ServerConfig cfg)
    : tok_(t), be_(b), cfg_(std::move(cfg)), id_nonce_(make_instance_nonce()) {
  if (cfg_.model_name.empty()) cfg_.model_name = be_.model_id();
  max_conns_ = std::max(1, cfg_.max_connections);
}

std::string Server::next_request_suffix() {
  return id_nonce_ + "_" + std::to_string(++req_counter_);
}
Server::~Server() {
  stop();
  if (wake_pipe_[0] >= 0) { ::close(wake_pipe_[0]); wake_pipe_[0] = -1; }
  if (wake_pipe_[1] >= 0) { ::close(wake_pipe_[1]); wake_pipe_[1] = -1; }
}

enum class UiReadResult { Ok, NotFound, TooLarge, Invalid };

static UiReadResult read_ui_file(const std::string& path, size_t max_bytes, std::string& out, std::string* err) {
  out.clear();
  if (path.empty()) {
    if (err) *err = "UI file not available";
    return UiReadResult::NotFound;
  }
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0) {
    if (errno == ENOENT) {
      fprintf(stderr, "macseek: UI file not found: '%s'\n", path.c_str());
      if (err) *err = "UI file not available";
      return UiReadResult::NotFound;
    }
    fprintf(stderr, "macseek: failed to stat UI file '%s': %s\n", path.c_str(), strerror(errno));
    if (err) *err = "failed to load UI file";
    return UiReadResult::Invalid;
  }
  if (!S_ISREG(st.st_mode)) {
    fprintf(stderr, "macseek: UI path is not a regular file: '%s'\n", path.c_str());
    if (err) *err = "failed to load UI file";
    return UiReadResult::Invalid;
  }
  if (st.st_size < 0 || (uint64_t)st.st_size > max_bytes) {
    fprintf(stderr, "macseek: UI file exceeds max_ui_bytes (%zu): '%s'\n", max_bytes, path.c_str());
    if (err) *err = "UI file exceeds maximum size";
    return UiReadResult::TooLarge;
  }
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) {
    if (errno == ENOENT) {
      fprintf(stderr, "macseek: UI file not found: '%s'\n", path.c_str());
      if (err) *err = "UI file not available";
      return UiReadResult::NotFound;
    }
    fprintf(stderr, "macseek: failed to open UI file '%s': %s\n", path.c_str(), strerror(errno));
    if (err) *err = "failed to load UI file";
    return UiReadResult::Invalid;
  }
  struct stat fst{};
  if (fstat(fileno(f), &fst) != 0 || !S_ISREG(fst.st_mode)) {
    fclose(f);
    fprintf(stderr, "macseek: UI path is not a regular file: '%s'\n", path.c_str());
    if (err) *err = "failed to load UI file";
    return UiReadResult::Invalid;
  }
  if (fst.st_size < 0 || (uint64_t)fst.st_size > max_bytes) {
    fclose(f);
    fprintf(stderr, "macseek: UI file exceeds max_ui_bytes (%zu): '%s'\n", max_bytes, path.c_str());
    if (err) *err = "UI file exceeds maximum size";
    return UiReadResult::TooLarge;
  }
  std::string html;
  html.reserve((size_t)fst.st_size);
  char b[65536];
  size_t k;
  while ((k = fread(b, 1, sizeof b, f)) > 0) {
    if (html.size() + k > max_bytes) {
      fclose(f);
      fprintf(stderr, "macseek: UI file exceeds max_ui_bytes (%zu): '%s'\n", max_bytes, path.c_str());
      if (err) *err = "UI file exceeds maximum size";
      return UiReadResult::TooLarge;
    }
    html.append(b, k);
  }
  const bool read_err = ferror(f) != 0;
  const int saved_errno = errno;
  fclose(f);
  if (read_err) {
    fprintf(stderr, "macseek: failed to read UI file '%s': %s\n", path.c_str(), strerror(saved_errno));
    if (err) *err = "failed to load UI file";
    return UiReadResult::Invalid;
  }
  out = std::move(html);
  return UiReadResult::Ok;
}

bool Server::start(std::string* err) {
  if (cfg_.port < 0 || cfg_.port > 65535) {
    if (err) *err = "invalid port " + std::to_string(cfg_.port) + " (expected 0..65535)";
    return false;
  }
  std::string bind_host = cfg_.host == "localhost" ? "127.0.0.1" : cfg_.host;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)cfg_.port);
  if (inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
    if (err) *err = "invalid IPv4 host '" + cfg_.host + "' (expected an IPv4 address or 'localhost')";
    return false;
  }

  if (!cfg_.ui_path.empty()) {
    struct stat st{};
    if (::stat(cfg_.ui_path.c_str(), &st) != 0) {
      if (errno != ENOENT) {
        if (err) *err = "failed to stat UI file '" + cfg_.ui_path + "': " + strerror(errno);
        return false;
      }
    } else {
      if (!S_ISREG(st.st_mode)) {
        if (err) *err = "UI path is not a regular file: " + cfg_.ui_path;
        return false;
      }
      if (st.st_size < 0 || (uint64_t)st.st_size > cfg_.max_ui_bytes) {
        if (err) {
          *err = "UI file exceeds max_ui_bytes (" + std::to_string(cfg_.max_ui_bytes) + "): " + cfg_.ui_path;
        }
        return false;
      }
    }
  }

  if (wake_pipe_[0] < 0) {
    if (::pipe(wake_pipe_) != 0) {
      if (err) *err = std::string("pipe() failed: ") + strerror(errno);
      return false;
    }
    fcntl(wake_pipe_[0], F_SETFL, O_NONBLOCK);
    fcntl(wake_pipe_[1], F_SETFL, O_NONBLOCK);
    fcntl(wake_pipe_[0], F_SETFD, FD_CLOEXEC);
    fcntl(wake_pipe_[1], F_SETFD, FD_CLOEXEC);
  } else {
    char drain[64];
    while (::read(wake_pipe_[0], drain, sizeof drain) > 0) {}
  }

  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) { if (err) *err = "socket() failed"; return false; }
  int one = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  int lflags = fcntl(listen_fd_, F_GETFL, 0);
  if (lflags >= 0) fcntl(listen_fd_, F_SETFL, lflags | O_NONBLOCK);
  fcntl(listen_fd_, F_SETFD, FD_CLOEXEC);
  if (::bind(listen_fd_, (sockaddr*)&addr, sizeof addr) != 0) {
    if (err) *err = "bind() failed on " + bind_host + ":" + std::to_string(cfg_.port) + ": " + strerror(errno);
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  if (::listen(listen_fd_, std::max(64, max_conns_)) != 0) {
    if (err) *err = "listen() failed";
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  socklen_t len = sizeof addr;
  getsockname(listen_fd_, (sockaddr*)&addr, &len);
  port_ = ntohs(addr.sin_port);
  bound_host_ = bind_host;
  const uint32_t ip_host = ntohl(addr.sin_addr.s_addr);
  loopback_ = ((ip_host >> 24) & 0xFFu) == 127u;
  if (!loopback_) {
    if (cfg_.api_key.empty()) {
      fprintf(stderr,
              "macseek: WARNING: listening on non-loopback address %s:%d without API key authentication "
              "(set --api-key or MACSEEK_API_KEY)\n",
              bound_host_.c_str(), port_);
    } else {
      fprintf(stderr, "macseek: WARNING: listening on non-loopback address %s:%d (API key auth enabled)\n",
              bound_host_.c_str(), port_);
    }
  }
  stopping_ = false;

  const int n_workers = std::max(1, std::min(cfg_.worker_threads, max_conns_));
  try {
    workers_.reserve((size_t)n_workers);
    for (int i = 0; i < n_workers; i++) {
      workers_.emplace_back([this] { worker_loop(); });
    }
    accept_thr_ = std::thread([this] { accept_loop(); });
  } catch (const std::system_error& e) {
    if (err) *err = std::string("failed to start server thread: ") + e.what();
    stop();
    return false;
  }
  return true;
}

void Server::stop() {
  std::lock_guard<std::mutex> lk(stop_mu_);
  if (listen_fd_ < 0 && !accept_thr_.joinable() && workers_.empty()) {
    stopping_ = true;
    return;
  }
  std::vector<int> pending_to_close;
  {
    std::lock_guard<std::mutex> plk(pool_mu_);
    stopping_ = true;
    // Half-close reads so blocked request readers wake, while keeping the write side open so active SSE
    // streams can emit their final server_shutdown + [DONE] frames.
    for (int fd : active_fds_) ::shutdown(fd, SHUT_RD);
    while (!pending_fds_.empty()) {
      int fd = pending_fds_.front();
      pending_fds_.pop_front();
      active_fds_.erase(fd);
      pending_to_close.push_back(fd);
    }
  }
  for (int fd : pending_to_close) ::close(fd);
  pool_cv_.notify_all();
  if (wake_pipe_[1] >= 0) {
    char b = 1;
    ssize_t ignored = ::write(wake_pipe_[1], &b, 1);
    (void)ignored;
  }
  if (accept_thr_.joinable()) accept_thr_.join();
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  // Keep the write side open briefly so active SSE streams can flush their final shutdown event, but bound
  // teardown for stalled/slow clients by forcing SHUT_RDWR once the grace period expires.
  {
    constexpr auto kShutdownWriteGrace = std::chrono::milliseconds(250);
    const auto deadline = SteadyClock::now() + kShutdownWriteGrace;
    std::unique_lock<std::mutex> plk(pool_mu_);
    pool_cv_.wait_until(plk, deadline, [&] { return active_fds_.empty(); });
    for (int fd : active_fds_) ::shutdown(fd, SHUT_RDWR);
  }
  for (auto& w : workers_) {
    if (w.joinable()) w.join();
  }
  workers_.clear();
}

void Server::wait() {
  wait(nullptr, -1);
}

void Server::wait(const volatile sig_atomic_t* stop_flag, int wake_fd) {
  while (!stopping_.load(std::memory_order_acquire)) {
    if (stop_flag && *stop_flag != 0) break;
    struct pollfd pfds[2]{};
    nfds_t nfds = 0;
    if (wake_pipe_[0] >= 0) {
      pfds[nfds].fd = wake_pipe_[0];
      pfds[nfds].events = POLLIN;
      nfds++;
    }
    if (wake_fd >= 0) {
      pfds[nfds].fd = wake_fd;
      pfds[nfds].events = POLLIN;
      nfds++;
    }
    if (nfds == 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      continue;
    }
    int rc = ::poll(pfds, nfds, 100);
    if (rc < 0 && errno != EINTR) break;
    if (wake_fd >= 0) {
      for (nfds_t i = 0; i < nfds; i++) {
        if (pfds[i].fd == wake_fd && (pfds[i].revents & POLLIN)) {
          char drain[64];
          while (::read(wake_fd, drain, sizeof drain) > 0) {}
        }
      }
    }
  }
}

void Server::close_client_fd(int fd) {
  {
    std::lock_guard<std::mutex> plk(pool_mu_);
    active_fds_.erase(fd);
  }
  pool_cv_.notify_all();
  ::close(fd);
}

void Server::worker_loop() {
  while (true) {
    int fd = -1;
    {
      std::unique_lock<std::mutex> lk(pool_mu_);
      pool_cv_.wait(lk, [&] { return stopping_.load(std::memory_order_relaxed) || !pending_fds_.empty(); });
      if (stopping_.load(std::memory_order_relaxed)) return;
      fd = pending_fds_.front();
      pending_fds_.pop_front();
    }
    try {
      serve_conn(fd);
    } catch (const std::exception& e) {
      fprintf(stderr, "http: uncaught exception in worker: %s\n", e.what());
    } catch (...) {
      fprintf(stderr, "http: uncaught unknown exception in worker\n");
    }
    close_client_fd(fd);
  }
}

void Server::accept_loop() {
  struct PendingReject {
    int fd = -1;
    size_t offset = 0;
    SteadyClock::time_point deadline{};
  };

  const std::string reject_body = error_json("server busy: max connections reached", "server_error");
  std::string reject_resp = "HTTP/1.1 503 " + std::string(status_text(503)) + "\r\n";
  reject_resp += "Content-Type: application/json\r\n";
  reject_resp += "Content-Length: " + std::to_string(reject_body.size()) + "\r\n";
  reject_resp += kBaselineSecurityHeaders;
  reject_resp += kApiCspHeader;
  reject_resp += "Cache-Control: no-store\r\n";
  reject_resp += "Connection: close\r\n";
  reject_resp += "\r\n";
  reject_resp += reject_body;

  const int reject_to = cfg_.write_timeout_ms > 0 ? std::min(cfg_.write_timeout_ms, 250) : 250;
  const int nb_send_flags = send_flags(true);

  // Attempt one non-blocking ::send (retrying only EINTR). Returns true if more bytes remain
  // and the socket should wait for POLLOUT; returns false if complete or a fatal error occurred.
  auto advance_reject = [&](int fd, size_t& offset) -> bool {
    while (offset < reject_resp.size()) {
      ssize_t k = ::send(fd, reject_resp.data() + offset, reject_resp.size() - offset, nb_send_flags);
      if (k > 0) {
        offset += (size_t)k;
        return offset < reject_resp.size();
      }
      if (k == 0) return false;
      if (errno == EINTR) continue;
      if (errno == EAGAIN || errno == EWOULDBLOCK) return true;
      return false;
    }
    return false;
  };

  std::vector<PendingReject> pending_rejects;
  struct PendingRejectGuard {
    std::vector<PendingReject>& list;
    ~PendingRejectGuard() {
      for (const auto& pr : list) {
        if (pr.fd >= 0) ::close(pr.fd);
      }
      list.clear();
    }
  } pending_guard{pending_rejects};

  constexpr int kAcceptBackoffInitMs = 10;
  constexpr int kAcceptBackoffMaxMs = 200;
  constexpr int kPollTransientWaitMs = 10;
  constexpr auto kErrLogInterval = std::chrono::seconds(1);

  SteadyClock::time_point accept_backoff_until{};
  int accept_backoff_ms = kAcceptBackoffInitMs;
  SteadyClock::time_point last_accept_err_log{};
  bool has_accept_err_log = false;
  SteadyClock::time_point last_poll_err_log{};
  bool has_poll_err_log = false;

  auto log_transient_err = [&](SteadyClock::time_point& last_log, bool& has_logged, const char* op, int err) {
    const auto now = SteadyClock::now();
    if (!has_logged || (now - last_log) >= kErrLogInterval) {
      fprintf(stderr, "http: %s transient error (errno=%d: %s)\n", op, err, strerror(err));
      last_log = now;
      has_logged = true;
    }
  };

  std::vector<struct pollfd> pfds;
  while (!stopping_.load(std::memory_order_relaxed)) {
    bool in_accept_backoff = false;
    if (accept_backoff_until != SteadyClock::time_point{}) {
      if (SteadyClock::now() < accept_backoff_until) {
        in_accept_backoff = true;
      } else {
        accept_backoff_until = SteadyClock::time_point{};
      }
    }

    pfds.clear();
    pfds.push_back(pollfd{listen_fd_, in_accept_backoff ? short{0} : short{POLLIN}, 0});
    pfds.push_back(pollfd{wake_pipe_[0], POLLIN, 0});
    int poll_to = in_accept_backoff ? remaining_ms(accept_backoff_until) : -1;
    if (!pending_rejects.empty()) {
      for (const auto& pr : pending_rejects) {
        const int rem = remaining_ms(pr.deadline);
        poll_to = (poll_to < 0) ? rem : std::min(poll_to, rem);
        pfds.push_back(pollfd{pr.fd, POLLOUT, 0});
      }
    }
    int rc = ::poll(pfds.data(), (nfds_t)pfds.size(), poll_to);
    if (rc < 0) {
      const int err = errno;
      if (err == EINTR) continue;
      if (err == EAGAIN || err == ENOMEM) {
        log_transient_err(last_poll_err_log, has_poll_err_log, "poll", err);
        const auto wake_at = SteadyClock::now() + std::chrono::milliseconds(kPollTransientWaitMs);
        while (!stopping_.load(std::memory_order_relaxed) && SteadyClock::now() < wake_at) {
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        continue;
      }
      if (!stopping_.load(std::memory_order_relaxed)) {
        fprintf(stderr, "http: poll failed (errno=%d: %s), exiting accept loop\n", err, strerror(err));
      }
      break;
    }
    if (stopping_.load(std::memory_order_relaxed) || (pfds[1].revents & POLLIN)) break;

    if (!pending_rejects.empty()) {
      const auto now = SteadyClock::now();
      size_t keep = 0;
      for (size_t i = 0; i < pending_rejects.size(); i++) {
        auto& pr = pending_rejects[i];
        const short revents = pfds[2 + i].revents;
        bool close_now = false;
        if (revents & (POLLERR | POLLHUP | POLLNVAL)) {
          close_now = true;
        } else {
          const bool expired = now >= pr.deadline;
          if ((revents & POLLOUT) || expired) {
            if (!advance_reject(pr.fd, pr.offset) || expired) {
              close_now = true;
            }
          }
        }
        if (close_now) {
          ::close(pr.fd);
        } else {
          if (keep != i) pending_rejects[keep] = pr;
          keep++;
        }
      }
      pending_rejects.resize(keep);
    }

    if (!(pfds[0].revents & POLLIN)) continue;

    while (!stopping_.load(std::memory_order_relaxed)) {
      int fd = ::accept(listen_fd_, nullptr, nullptr);
      if (fd < 0) {
        const int err = errno;
        if (err == EAGAIN || err == EWOULDBLOCK) break;
        if (err == EINTR || err == ECONNABORTED) continue;
        if (err == EMFILE || err == ENFILE || err == ENOBUFS || err == ENOMEM) {
          if (err == EMFILE || err == ENFILE) {
            for (const auto& pr : pending_rejects) {
              if (pr.fd >= 0) ::close(pr.fd);
            }
            pending_rejects.clear();
          }
          log_transient_err(last_accept_err_log, has_accept_err_log, "accept", err);
          accept_backoff_until = SteadyClock::now() + std::chrono::milliseconds(accept_backoff_ms);
          accept_backoff_ms = std::min(accept_backoff_ms * 2, kAcceptBackoffMaxMs);
          break;
        }
        if (!stopping_.load(std::memory_order_relaxed)) {
          fprintf(stderr, "http: accept failed (errno=%d: %s), exiting accept loop\n", err, strerror(err));
        }
        return;
      }
      accept_backoff_ms = kAcceptBackoffInitMs;
      accept_backoff_until = SteadyClock::time_point{};
      int cflags = fcntl(fd, F_GETFL, 0);
      if (cflags >= 0) fcntl(fd, F_SETFL, cflags | O_NONBLOCK);
      fcntl(fd, F_SETFD, FD_CLOEXEC);
      int one = 1;
#ifdef SO_NOSIGPIPE
      setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
      setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
      int rcv_to = std::max({cfg_.header_timeout_ms, cfg_.body_timeout_ms, cfg_.keep_alive_timeout_ms});
      int snd_to = std::max({cfg_.write_timeout_ms, cfg_.sse_write_timeout_ms, cfg_.send_timeout_ms});
      if (rcv_to > 0) set_sock_timeout(fd, SO_RCVTIMEO, std::max(rcv_to, 1000));
      if (snd_to > 0) set_sock_timeout(fd, SO_SNDTIMEO, std::max(snd_to, 1000));

      bool accepted = false;
      {
        std::lock_guard<std::mutex> lk(pool_mu_);
        if (!stopping_.load(std::memory_order_relaxed) && (int)active_fds_.size() < max_conns_) {
          active_fds_.insert(fd);
          pending_fds_.push_back(fd);
          accepted = true;
        }
      }
      if (accepted) {
        pool_cv_.notify_one();
      } else {
        if (!stopping_.load(std::memory_order_relaxed)) {
          size_t offset = 0;
          if (advance_reject(fd, offset) && (int)pending_rejects.size() < max_conns_) {
            pending_rejects.push_back(
                PendingReject{fd, offset, SteadyClock::now() + std::chrono::milliseconds(reject_to)});
            fd = -1;
          }
        }
        if (fd >= 0) ::close(fd);
      }
    }
  }
}

static constexpr const char* kAllowGetHead = "Allow: GET, HEAD, OPTIONS\r\n";
static constexpr const char* kAllowPost = "Allow: POST, OPTIONS\r\n";

enum class RouteKind {
  PublicGetHead,
  ProtectedGetHead,
  ProtectedPost,
  NotFound,
};

static RouteKind classify_route(std::string_view path) {
  if (path == "/health" || path == "/v1/health" || path == "/" || path == "/index.html") {
    return RouteKind::PublicGetHead;
  }
  if (path == "/v1/stats" || path == "/stats" || path == "/props" || path == "/v1/props" ||
      path == "/v1/models" || path == "/models") {
    return RouteKind::ProtectedGetHead;
  }
  if (path == "/v1/tokenize" || path == "/tokenize" ||
      path == "/v1/chat/completions" || path == "/chat/completions" ||
      path == "/v1/completions" || path == "/completions") {
    return RouteKind::ProtectedPost;
  }
  return RouteKind::NotFound;
}

struct ConnectionTokens {
  bool close = false;
  bool keep_alive = false;
};

// RFC 9110 §7.6.1: Connection is a comma-separated list of case-insensitive tokens.
static ConnectionTokens parse_connection_header(std::string_view value) {
  ConnectionTokens out;
  size_t pos = 0;
  while (pos <= value.size()) {
    size_t comma = value.find(',', pos);
    std::string_view seg = (comma == std::string_view::npos) ? value.substr(pos) : value.substr(pos, comma - pos);
    std::string_view tok = trim_ows(seg);
    if (!tok.empty()) {
      if (iequals_ascii(tok, "close")) {
        out.close = true;
      } else if (iequals_ascii(tok, "keep-alive")) {
        out.keep_alive = true;
      }
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return out;
}

void Server::serve_conn(int fd) {
  std::string buf;
  bool first_req = true;
  while (!stopping_.load(std::memory_order_relaxed)) {
    if (buf.empty() && buf.capacity() > kMaxRetainedBuf) {
      std::string().swap(buf);
    }
    HttpRequest rq;
    size_t content_length = 0;
    std::string err;
    int status = 0;
    ReadError err_kind = ReadError::None;
    ReadTimeouts rt;
    rt.idle_ms = first_req ? -1 : cfg_.keep_alive_timeout_ms;
    rt.header_ms = cfg_.header_timeout_ms;
    rt.body_ms = cfg_.body_timeout_ms;

    auto send_read_error = [&](const std::string& cors_hdrs) {
      if (stopping_.load(std::memory_order_relaxed) || err_kind == ReadError::Closed ||
          err_kind == ReadError::IdleTimeout) {
        return;
      }
      int code = status ? status : 400;
      if (err_kind == ReadError::Timeout) code = 408;
      else if (err_kind == ReadError::TooLarge && status == 0) code = 413;
      if (!err.empty()) {
        const bool send_body = (rq.method != "HEAD");
        send_response(fd, code, error_json(err), false, cors_hdrs, cfg_.write_timeout_ms, "", "application/json",
                      send_body);
      }
    };

    if (!read_headers(fd, buf, rq, content_length, &err, &status,
                      cfg_.max_header_bytes, cfg_.max_header_count, cfg_.max_request_line_bytes,
                      rt, &err_kind)) {
      send_read_error("");
      return;
    }
    first_req = false;
    const ConnectionTokens conn = parse_connection_header(rq.header("connection"));
    bool keep_alive = (rq.version == "HTTP/1.1") ? !conn.close : (conn.keep_alive && !conn.close);
    if (keep_alive) {
      std::lock_guard<std::mutex> lk(pool_mu_);
      if (!pending_fds_.empty()) keep_alive = false;
    }

    const int wto = cfg_.write_timeout_ms;
    const bool send_body = (rq.method != "HEAD");
    const bool is_get_or_head = (rq.method == "GET" || rq.method == "HEAD");
    const std::string origin = rq.header("origin");
    const std::string cors_hdrs = cors_headers(origin, cfg_.cors_origins, false);

    const bool has_unread_body = (content_length > 0 || rq.chunked);

    // Enforce Host header validation before OPTIONS, route classification, auth, or body reads
    // so unknown paths/methods cannot bypass DNS-rebinding protection.
    if (loopback_ || !cfg_.allowed_hosts.empty()) {
      if (!host_allowed(rq.header("host"), loopback_, bound_host_, port_, cfg_.allowed_hosts)) {
        const bool ka = keep_alive && !has_unread_body;
        if (!send_response(fd, 403, error_json("invalid Host header"), ka, "", wto, "",
                           "application/json", send_body) || !ka) {
          return;
        }
        continue;
      }
    }

    // Public OPTIONS preflight (bodyless, no auth required)
    if (rq.method == "OPTIONS") {
      if (has_unread_body) {
        send_response(fd, 413, error_json("request body not allowed"), false, cors_hdrs, wto, "",
                      "application/json", send_body);
        return;
      }
      if (!handle(fd, rq, keep_alive) || !keep_alive) return;
      continue;
    }

    const RouteKind route = classify_route(rq.path);

    // Public GET/HEAD routes (/health, /v1/health, /, /index.html) require no auth
    if (route == RouteKind::PublicGetHead) {
      if (content_length > cfg_.max_body_bytes) {
        send_response(fd, 413, error_json("body too large"), false, cors_hdrs, wto, "",
                      "application/json", send_body);
        return;
      }
      if (!is_get_or_head) {
        const bool ka = keep_alive && !has_unread_body;
        if (!send_response(fd, 405, error_json("use GET or HEAD"), ka, cors_hdrs, wto, kAllowGetHead,
                           "application/json", send_body) || !ka) {
          return;
        }
        continue;
      }
      if (has_unread_body) {
        send_response(fd, 413, error_json("request body not allowed"), false, cors_hdrs, wto, "",
                      "application/json", send_body);
        return;
      }
      if (!handle(fd, rq, keep_alive) || !keep_alive) return;
      continue;
    }

    // Authenticate before reading any request body
    if (!cfg_.api_key.empty()) {
      const std::string auth = rq.header("authorization");
      bool authorized = false;
      if (auth.size() >= 7 && lower(auth.substr(0, 7)) == "bearer ") {
        authorized = constant_time_equals(std::string_view(auth).substr(7), cfg_.api_key);
      }
      if (!authorized) {
        const bool ka = keep_alive && !has_unread_body;
        if (!send_response(fd, 401, error_json("missing or invalid API key", "authentication_error"),
                           ka, cors_hdrs, wto, "WWW-Authenticate: Bearer\r\n", "application/json",
                           send_body) || !ka) {
          return;
        }
        continue;
      }
    }

    // Protected GET/HEAD routes
    if (route == RouteKind::ProtectedGetHead) {
      if (content_length > cfg_.max_body_bytes) {
        send_response(fd, 413, error_json("body too large"), false, cors_hdrs, wto, "",
                      "application/json", send_body);
        return;
      }
      if (!is_get_or_head) {
        const bool ka = keep_alive && !has_unread_body;
        if (!send_response(fd, 405, error_json("use GET or HEAD"), ka, cors_hdrs, wto, kAllowGetHead,
                           "application/json", send_body) || !ka) {
          return;
        }
        continue;
      }
      if (has_unread_body) {
        send_response(fd, 413, error_json("request body not allowed"), false, cors_hdrs, wto, "",
                      "application/json", send_body);
        return;
      }
      if (!handle(fd, rq, keep_alive) || !keep_alive) return;
      continue;
    }

    // Reject unknown paths and disallowed methods before reading any body
    if (route == RouteKind::NotFound) {
      const bool ka = keep_alive && !has_unread_body;
      if (!send_response(fd, 404, error_json("not found: " + rq.path), ka, cors_hdrs, wto, "",
                         "application/json", send_body) || !ka) {
        return;
      }
      continue;
    }
    if (rq.method != "POST") {
      const bool ka = keep_alive && !has_unread_body;
      if (!send_response(fd, 405, error_json("use POST"), ka, cors_hdrs, wto, kAllowPost,
                         "application/json", send_body) || !ka) {
        return;
      }
      continue;
    }

    // Authenticated POST to a known body-accepting endpoint: validate Origin and Content-Type
    // before buffering any request body (check Origin first so cross-origin non-JSON gets 403).
    if (!request_origin_allowed(rq, bound_host_, port_, cfg_.cors_origins)) {
      const bool ka = keep_alive && !has_unread_body;
      if (!send_response(fd, 403, error_json("origin not allowed"), ka, cors_hdrs, wto) || !ka) {
        return;
      }
      continue;
    }
    if (!is_json_content_type(rq.header("content-type"))) {
      const bool ka = keep_alive && !has_unread_body;
      if (!send_response(fd, 415, error_json("Content-Type must be application/json"), ka, cors_hdrs, wto) || !ka) {
        return;
      }
      continue;
    }

    if (!read_body(fd, buf, rq, content_length, cfg_.max_body_bytes, &err, &status, rt, &err_kind)) {
      send_read_error(cors_hdrs);
      return;
    }
    if (buf.empty() && buf.capacity() > kMaxRetainedBuf) {
      std::string().swap(buf);
    }
    if (!handle(fd, rq, keep_alive) || !keep_alive) return;
  }
}

bool Server::handle(int fd, const HttpRequest& rq, bool& keep_alive) {
  const int wto = cfg_.write_timeout_ms;
  const bool send_body = (rq.method != "HEAD");
  const bool is_get_or_head = (rq.method == "GET" || rq.method == "HEAD");
  if (loopback_ || !cfg_.allowed_hosts.empty()) {
    if (!host_allowed(rq.header("host"), loopback_, bound_host_, port_, cfg_.allowed_hosts)) {
      return send_response(fd, 403, error_json("invalid Host header"), keep_alive, "", wto, "",
                           "application/json", send_body);
    }
  }
  const std::string origin = rq.header("origin");
  if (rq.method == "OPTIONS") {
    const std::string req_hdrs = rq.header("access-control-request-headers");
    std::string h = "HTTP/1.1 204 No Content\r\n" +
                    std::string(kBaselineSecurityHeaders) + kApiCspHeader +
                    "Cache-Control: no-store\r\n" +
                    cors_headers(origin, cfg_.cors_origins, true, req_hdrs) +
                    (keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n") + "\r\n";
    return send_str(fd, h, wto);
  }
  const std::string cors_hdrs = cors_headers(origin, cfg_.cors_origins, false);
  if (rq.path == "/health" || rq.path == "/v1/health") {
    if (!is_get_or_head) {
      return send_response(fd, 405, error_json("use GET or HEAD"), keep_alive, cors_hdrs, wto, kAllowGetHead,
                           "application/json", send_body);
    }
    return send_response(fd, 200, "{\"status\": \"ok\"}", keep_alive, cors_hdrs, wto, "", "application/json",
                         send_body);
  }
  if (rq.path == "/" || rq.path == "/index.html") {
    if (!is_get_or_head) {
      return send_response(fd, 405, error_json("use GET or HEAD"), keep_alive, cors_hdrs, wto, kAllowGetHead,
                           "application/json", send_body);
    }
    std::string html;
    std::string ui_err;
    switch (read_ui_file(cfg_.ui_path, cfg_.max_ui_bytes, html, &ui_err)) {
      case UiReadResult::Ok:
        return send_response(fd, 200, html, keep_alive, cors_hdrs, wto, "",
                             "text/html; charset=utf-8", send_body, kUiCspHeader);
      case UiReadResult::NotFound:
        return send_response(fd, 404, error_json(ui_err), keep_alive, cors_hdrs, wto, "", "application/json",
                             send_body);
      case UiReadResult::TooLarge:
        return send_response(fd, 413, error_json(ui_err), keep_alive, cors_hdrs, wto, "", "application/json",
                             send_body);
      case UiReadResult::Invalid:
        return send_response(fd, 500, error_json(ui_err), keep_alive, cors_hdrs, wto, "", "application/json",
                             send_body);
    }
  }
  if (!cfg_.api_key.empty()) {
    const std::string auth = rq.header("authorization");
    bool authorized = false;
    if (auth.size() >= 7 && lower(auth.substr(0, 7)) == "bearer ") {
      authorized = constant_time_equals(std::string_view(auth).substr(7), cfg_.api_key);
    }
    if (!authorized) {
      return send_response(fd, 401, error_json("missing or invalid API key", "authentication_error"), keep_alive,
                           cors_hdrs, wto, "WWW-Authenticate: Bearer\r\n", "application/json", send_body);
    }
  }
  if (rq.path == "/v1/stats" || rq.path == "/stats") {
    if (!is_get_or_head) {
      return send_response(fd, 405, error_json("use GET or HEAD"), keep_alive, cors_hdrs, wto, kAllowGetHead,
                           "application/json", send_body);
    }
    return send_response(fd, 200, be_.status_json(), keep_alive, cors_hdrs, wto, "", "application/json", send_body);
  }
  if (rq.path == "/props" || rq.path == "/v1/props") {
    if (!is_get_or_head) {
      return send_response(fd, 405, error_json("use GET or HEAD"), keep_alive, cors_hdrs, wto, kAllowGetHead,
                           "application/json", send_body);
    }
    const BackendCapabilities cap = be_.capabilities();
    Value r = Value::object();
    r.set("model", Value(cfg_.model_name));
    r.set("n_ctx", Value((long long)be_.max_context()));
    r.set("default_max_tokens", Value((long long)cfg_.default_max_tokens));
    r.set("max_body_bytes", Value((long long)cfg_.max_body_bytes));
    r.set("tokenize", Value(true));
    Value sp = Value::array();
    for (const char* k : {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty",
                          "repeat_last_n", "seed", "max_tokens", "max_completion_tokens", "stop", "logit_bias", "ignore_eos",
                          "stream", "stream_options.include_usage", "reasoning_effort", "thinking", "chat_template_kwargs",
                          "tools", "tool_choice", "response_format"})
      sp.push_back(Value(k));
    r.set("supported_params", std::move(sp));
    Value mod = Value::object();
    mod.set("vision", Value(cap.vision_loaded));
    r.set("modalities", std::move(mod));
    r.set("vision_loaded", Value(cap.vision_loaded));
    if (cap.vision_loaded) {
      Value vl = Value::object();
      vl.set("max_images_per_request", Value((long long)cap.max_images_per_request));
      vl.set("max_image_edge", Value((long long)cap.max_image_edge));
      vl.set("max_image_pixels", Value((long long)cap.max_image_pixels));
      vl.set("max_request_pixels", Value((long long)cap.max_request_pixels));
      vl.set("max_image_bytes", Value((long long)cap.max_image_bytes));
      r.set("vision_limits", std::move(vl));
    }
    Value spec = Value::object();
    spec.set("enabled", Value(cap.spec_k >= 2));
    spec.set("spec_k", Value((long long)cap.spec_k));
    r.set("speculation", std::move(spec));
    Value extra = be_.props_extra();
    if (extra.is_object()) {
      for (auto& kv : extra.obj()) {
        if (!r.has(kv.first)) r.set(kv.first, std::move(kv.second));
      }
    }
    return send_response(fd, 200, r.dump(), keep_alive, cors_hdrs, wto, "", "application/json", send_body);
  }
  if (rq.path == "/v1/models" || rq.path == "/models") {
    if (!is_get_or_head) {
      return send_response(fd, 405, error_json("use GET or HEAD"), keep_alive, cors_hdrs, wto, kAllowGetHead,
                           "application/json", send_body);
    }
    Value m = Value::object();
    m.set("id", Value(cfg_.model_name));
    m.set("object", Value("model"));
    m.set("created", Value((long long)time(nullptr)));
    m.set("owned_by", Value("macseek"));
    Value data = Value::array();
    data.push_back(std::move(m));
    Value r = Value::object();
    r.set("object", Value("list"));
    r.set("data", std::move(data));
    return send_response(fd, 200, r.dump(), keep_alive, cors_hdrs, wto, "", "application/json", send_body);
  }
  if (rq.path == "/v1/tokenize" || rq.path == "/tokenize") {
    if (rq.method != "POST") {
      return send_response(fd, 405, error_json("use POST"), keep_alive, cors_hdrs, wto, kAllowPost,
                           "application/json", send_body);
    }
    if (!request_origin_allowed(rq, bound_host_, port_, cfg_.cors_origins)) {
      return send_response(fd, 403, error_json("origin not allowed"), keep_alive, cors_hdrs, wto);
    }
    return handle_tokenize(fd, rq, keep_alive, cors_hdrs);
  }
  if (rq.path == "/v1/chat/completions" || rq.path == "/chat/completions") {
    if (rq.method != "POST") {
      return send_response(fd, 405, error_json("use POST"), keep_alive, cors_hdrs, wto, kAllowPost,
                           "application/json", send_body);
    }
    if (!request_origin_allowed(rq, bound_host_, port_, cfg_.cors_origins)) {
      return send_response(fd, 403, error_json("origin not allowed"), keep_alive, cors_hdrs, wto);
    }
    return handle_chat(fd, rq, keep_alive, cors_hdrs);
  }
  if (rq.path == "/v1/completions" || rq.path == "/completions") {
    if (rq.method != "POST") {
      return send_response(fd, 405, error_json("use POST"), keep_alive, cors_hdrs, wto, kAllowPost,
                           "application/json", send_body);
    }
    if (!request_origin_allowed(rq, bound_host_, port_, cfg_.cors_origins)) {
      return send_response(fd, 403, error_json("origin not allowed"), keep_alive, cors_hdrs, wto);
    }
    return handle_completion(fd, rq, keep_alive, cors_hdrs);
  }
  return send_response(fd, 404, error_json("not found: " + rq.path), keep_alive, cors_hdrs, wto, "",
                       "application/json", send_body);
}

namespace {

constexpr size_t kMaxLogitBiasEntries = 256;
constexpr size_t kMaxStopStrings = 16;
constexpr size_t kMaxStopBytes = 256;

bool parse_params(const Value& body, int default_max, int32_t n_vocab, GenParams& p, std::string* err) {
  auto fail = [&](const std::string& msg) {
    if (err) *err = msg;
    return false;
  };
  p = GenParams{};
  p.max_tokens = default_max;

  const Value* mt = body.find("max_tokens");
  if (mt && !mt->is_null()) {
    if (!mt->try_as_int<int>(p.max_tokens, 1))
      return fail("max_tokens must be an integer >= 1");
  }
  const Value* mct = body.find("max_completion_tokens");
  if (mct && !mct->is_null()) {
    if (!mct->try_as_int<int>(p.max_tokens, 1))
      return fail("max_completion_tokens must be an integer >= 1");
  }
  if (const Value* n = body.find("n"); n && !n->is_null()) {
    int n_val = 1;
    if (!n->try_as_int<int>(n_val, 1))
      return fail("n must be an integer >= 1");
    if (n_val > 1)
      return fail("only n=1 is supported");
  }

  auto parse_double_range = [&](const char* key, double& dst, double lo, double hi, bool lo_inclusive) -> bool {
    const Value* v = body.find(key);
    if (!v || v->is_null()) return true;
    if (!v->is_number()) return fail(std::string(key) + " must be a finite number");
    const double d = v->as_double();
    if (!std::isfinite(d) || (lo_inclusive ? d < lo : d <= lo) || d > hi)
      return fail(std::string(key) + " out of valid range");
    dst = d;
    return true;
  };

  if (!parse_double_range("temperature", p.temperature, 0.0, 2.0, true)) return false;
  if (!parse_double_range("top_p", p.top_p, 0.0, 1.0, true)) return false;

  if (const Value* v = body.find("top_k"); v && !v->is_null()) {
    if (!v->try_as_int<int>(p.top_k, 0)) return fail("top_k must be a non-negative integer");
  }

  if (!parse_double_range("min_p", p.min_p, 0.0, 1.0, true)) return false;
  if (!parse_double_range("presence_penalty", p.presence_penalty, -2.0, 2.0, true)) return false;
  if (!parse_double_range("frequency_penalty", p.frequency_penalty, -2.0, 2.0, true)) return false;

  const Value* rp = body.find("repetition_penalty");
  if (!rp || rp->is_null()) rp = body.find("repeat_penalty");
  if (rp && !rp->is_null()) {
    if (!rp->is_number()) return fail("repetition_penalty must be a positive finite number");
    const double d = rp->as_double();
    if (!std::isfinite(d) || d < 0.01 || d > 100.0)
      return fail("repetition_penalty out of valid range");
    p.repetition_penalty = d;
  }

  if (const Value* v = body.find("repeat_last_n"); v && !v->is_null()) {
    if (!v->try_as_int<int>(p.repeat_last_n, -1)) return fail("repeat_last_n must be an integer >= -1");
  }

  if (const Value* v = body.find("seed"); v && !v->is_null()) {
    long long s = 0;
    uint64_t u = 0;
    if (v->try_as_int<long long>(s)) {
      p.seed = static_cast<uint64_t>(s);
      p.has_seed = true;
    } else if (v->try_as_int<uint64_t>(u)) {
      p.seed = u;
      p.has_seed = true;
    } else {
      return fail("seed must be a finite integer");
    }
  }

  if (const Value* v = body.find("ignore_eos"); v && !v->is_null()) {
    if (!v->is_bool()) return fail("ignore_eos must be a boolean");
    p.ignore_eos = v->as_bool();
  }

  if (const Value* lb = body.find("logit_bias"); lb && !lb->is_null()) {
    if (!lb->is_object()) return fail("logit_bias must be an object");
    if (lb->size() > kMaxLogitBiasEntries)
      return fail("logit_bias has too many entries (max " + std::to_string(kMaxLogitBiasEntries) + ")");
    p.logit_bias.reserve(lb->size());
    for (const auto& kv : lb->obj()) {
      int32_t tid = 0;
      const char* beg = kv.first.data();
      const char* end = beg + kv.first.size();
      auto res = std::from_chars(beg, end, tid);
      if (res.ec != std::errc() || res.ptr != end || tid < 0 || tid >= n_vocab)
        return fail("logit_bias key '" + kv.first + "' must be a token id in [0, " + std::to_string(n_vocab) + ")");
      if (!kv.second.is_number()) return fail("logit_bias value must be a finite number");
      const double bias = kv.second.as_double();
      if (!std::isfinite(bias) || bias < -100.0 || bias > 100.0)
        return fail("logit_bias value must be in [-100.0, 100.0]");
      p.logit_bias.push_back({tid, static_cast<float>(bias)});
    }
  }
  return true;
}

bool parse_stop(const Value& body, std::vector<std::string>& stop, std::string* err) {
  auto fail = [&](const std::string& msg) {
    if (err) *err = msg;
    return false;
  };
  stop.clear();
  const Value* s = body.find("stop");
  if (!s || s->is_null()) return true;
  if (s->is_string()) {
    if (s->str().size() > kMaxStopBytes)
      return fail("stop string exceeds max length of " + std::to_string(kMaxStopBytes) + " bytes");
    if (!s->str().empty()) stop.push_back(s->str());
    return true;
  }
  if (s->is_array()) {
    if (s->size() > kMaxStopStrings)
      return fail("too many stop strings (max " + std::to_string(kMaxStopStrings) + ")");
    for (const Value& v : s->arr()) {
      if (!v.is_string()) return fail("stop array elements must be strings");
      if (v.str().size() > kMaxStopBytes)
        return fail("stop string exceeds max length of " + std::to_string(kMaxStopBytes) + " bytes");
      if (!v.str().empty()) stop.push_back(v.str());
    }
    return true;
  }
  return fail("stop must be a string or an array of strings");
}

bool parse_stream_options(const Value& body, bool& stream, bool& include_usage, std::string& err) {
  stream = false;
  include_usage = false;
  if (const Value* sv = body.find("stream"); sv && !sv->is_null()) {
    if (!sv->is_bool()) {
      err = "stream must be a boolean";
      return false;
    }
    stream = sv->as_bool();
  }
  if (const Value* so = body.find("stream_options"); so && !so->is_null()) {
    if (!stream) {
      err = "stream_options can only be set when stream is true";
      return false;
    }
    if (!so->is_object()) {
      err = "stream_options must be an object";
      return false;
    }
    if (const Value* iu = so->find("include_usage"); iu && !iu->is_null()) {
      if (!iu->is_bool()) {
        err = "stream_options.include_usage must be a boolean";
        return false;
      }
      include_usage = iu->as_bool();
    }
  }
  return true;
}

Value timings_json(const GenStats& g) {
  Value t = Value::object();
  t.set("prompt_n", Value((long long)g.prompt_n));
  t.set("cache_n", Value((long long)g.cached_n));
  t.set("prompt_ms", Value(g.prompt_ms));
  const int pn = g.prompt_n - g.cached_n;
  t.set("prompt_per_second", Value(g.prompt_ms > 0 ? pn / (g.prompt_ms / 1e3) : 0.0));
  t.set("predicted_n", Value((long long)g.predicted_n));
  t.set("predicted_ms", Value(g.predicted_ms));
  t.set("predicted_per_second",
        Value(g.predicted_n >= 2 && std::isfinite(g.predicted_ms) && g.predicted_ms >= 1.0
                  ? g.predicted_n / (g.predicted_ms / 1e3)
                  : 0.0));
  return t;
}

const char* finish_str(Finish f, bool tool_calls) {
  if (tool_calls) return "tool_calls";
  switch (f) {
    case Finish::Length: return "length";
    case Finish::Error: return "error";
    default: return "stop";
  }
}

// Incremental text assembly with stop strings and a hold-back window so streamed text never contains (a prefix
// of) a stop string. `markers` are additional strings that end plain streaming (e.g. tool-call start).
struct TextStream {
  const tok::Tokenizer& t;
  tok::StreamDecoder dec;
  std::vector<std::string> stop;
  std::string text;     // full decoded text so far (truncated at a stop string)
  size_t emitted = 0;   // bytes of `text` already released
  bool stopped = false; // a stop string matched
  size_t hold = 0;
  TextStream(const tok::Tokenizer& tk, std::vector<std::string> st) : t(tk), dec(tk, true), stop(std::move(st)) {
    for (auto& s : stop) hold = std::max(hold, s.size());
  }
  // returns false when a stop string matched
  bool push(int32_t id) {
    text += dec.push(id);
    return check();
  }
  bool check() {
    size_t from = emitted > hold ? emitted - hold : 0;
    size_t best = std::string::npos;
    for (auto& s : stop) {
      if (s.empty()) continue;
      size_t p = text.find(s, from);
      if (p < best) best = p;
    }
    if (best != std::string::npos) {
      text.resize(best);
      emitted = std::min(emitted, text.size());
      stopped = true;
      return false;
    }
    return true;
  }
  void finish() {
    if (!stopped) {
      text += dec.flush();
      check();
    }
  }
  // releasable prefix length: everything except a tail that could still become a stop string
  size_t safe_end(bool final) const {
    if (final || stopped) return text.size();
    size_t from = emitted > hold ? emitted - hold : 0;
    size_t h = 0;
    for (auto& s : stop) {
      if (s.empty()) continue;
      h = std::max(h, partial_suffix(text, from, s));
    }
    return utf8_floor(text, text.size() - h, emitted);
  }
  // longest k < pat.size() such that text[from..] ends with pat[0..k)
  static size_t partial_suffix(const std::string& text, size_t from, const std::string& pat) {
    if (pat.empty()) return 0;
    size_t avail = text.size() - std::min(from, text.size());
    for (size_t k = std::min(pat.size() - 1, avail); k > 0; k--)
      if (text.compare(text.size() - k, k, pat, 0, k) == 0) return k;
    return 0;
  }
  static size_t utf8_floor(const std::string& text, size_t e, size_t lo) {
    while (e > lo && e < text.size() && ((unsigned char)text[e] & 0xC0) == 0x80) e--;
    return std::max(e, lo);
  }
};

// Extract explicit positive integer (width, height) metadata if present on an image block.
// Returns 1 if valid dims found, 0 if no dim metadata present, -1 if dim metadata is present but invalid.
int extract_explicit_image_dims(const Value& block, int& width, int& height, std::string* err) {
  auto try_obj = [&](const Value& obj) -> int {
    if (!obj.is_object()) return 0;
    const Value* vw = obj.find("width");
    const Value* vh = obj.find("height");
    const bool has_w = vw && !vw->is_null();
    const bool has_h = vh && !vh->is_null();
    if (!has_w && !has_h) return 0;
    if (!has_w || !has_h) {
      if (err) *err = "image block must specify both 'width' and 'height'";
      return -1;
    }
    int w = 0, h = 0;
    if (!vw->try_as_int<int>(w, 1, std::numeric_limits<int>::max()) ||
        !vh->try_as_int<int>(h, 1, std::numeric_limits<int>::max())) {
      if (err) *err = "image 'width' and 'height' must be positive integers";
      return -1;
    }
    width = w;
    height = h;
    return 1;
  };
  if (int rc = try_obj(block); rc != 0) return rc;
  if (const Value* iu = block.find("image_url"); iu && iu->is_object()) {
    if (int rc = try_obj(*iu); rc != 0) return rc;
  }
  if (const Value* src = block.find("source"); src && src->is_object()) {
    if (int rc = try_obj(*src); rc != 0) return rc;
  }
  return 0;
}

// Extract and base64-decode inline image bytes from an OpenAI/Anthropic/DeepSeek image block.
bool extract_inline_image_bytes(const Value& block, size_t max_bytes, std::vector<uint8_t>& out,
                                std::string* err, bool* over_budget) {
  if (over_budget) *over_budget = false;
  const size_t max_b64_chars = (max_bytes / 3 + 2) * 4 + 4096;
  auto extract = [&](const std::string& url, bool is_raw_b64) -> bool {
    if (is_raw_b64) {
      if (url.size() > max_b64_chars) {
        if (over_budget) *over_budget = true;
        if (err) *err = "base64 image payload exceeds compressed size limit";
        return false;
      }
      bool b64_over = false;
      if (!ms::decode_base64_bounded(url, out, max_bytes, &b64_over)) {
        if (b64_over) {
          if (over_budget) *over_budget = true;
          if (err) *err = "base64 image payload exceeds compressed size limit";
        } else if (err) {
          *err = "invalid base64 image data";
        }
        return false;
      }
      return true;
    }
    if (url.rfind("data:", 0) == 0) {
      const std::string_view url_sv(url);
      const size_t comma = url_sv.find(',');
      if (comma == std::string_view::npos || url_sv.substr(0, comma).find(";base64") == std::string_view::npos) {
        if (err) *err = "unsupported data: image URL (expected ;base64,)";
        return false;
      }
      const std::string_view payload = url_sv.substr(comma + 1);
      if (payload.size() > max_b64_chars) {
        if (over_budget) *over_budget = true;
        if (err) *err = "data: image URL exceeds compressed size limit";
        return false;
      }
      bool b64_over = false;
      if (!ms::decode_base64_bounded(payload, out, max_bytes, &b64_over)) {
        if (b64_over) {
          if (over_budget) *over_budget = true;
          if (err) *err = "data: image URL exceeds compressed size limit";
        } else if (err) {
          *err = "invalid base64 payload in data: image URL";
        }
        return false;
      }
      return true;
    }
    if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
      if (err) *err = "remote http(s) image URLs are disabled in local mode; send base64 data: URLs or width/height";
      return false;
    }
    if (err) *err = "local file image paths are not allowed over HTTP; send base64 data: URLs or width/height";
    return false;
  };

  if (block["data"].is_string() && !block["data"].str().empty()) {
    return extract(block["data"].str(), true);
  }
  if (block["source"].is_object()) {
    const auto& src = block["source"];
    if (src["data"].is_string() && !src["data"].str().empty()) return extract(src["data"].str(), true);
    if (src["url"].is_string() && !src["url"].str().empty()) return extract(src["url"].str(), false);
    if (err) *err = "image.source missing data or url";
    return false;
  }
  if (block["image_url"].is_object() && block["image_url"]["url"].is_string()) {
    return extract(block["image_url"]["url"].str(), false);
  }
  if (block["image_url"].is_string()) {
    return extract(block["image_url"].str(), false);
  }
  if (block["url"].is_string() && !block["url"].str().empty()) {
    return extract(block["url"].str(), false);
  }
  if (err) *err = "unrecognized image block format";
  return false;
}

constexpr size_t kHttpJsonMaxNodes = 65536;
constexpr size_t kHttpJsonMaxCompletionNodes = 300000;
constexpr size_t kHttpJsonMaxObjectKeys = 4096;

json::ParseOptions http_json_parse_options(size_t max_nodes = kHttpJsonMaxNodes) {
  json::ParseOptions opt;
  opt.max_nodes = max_nodes;
  opt.max_object_keys = kHttpJsonMaxObjectKeys;
  return opt;
}

size_t completion_json_max_nodes(int max_ctx) {
  size_t budget = kHttpJsonMaxNodes;
  if (max_ctx > 0) {
    const size_t ctx_nodes = static_cast<size_t>(max_ctx) + 4096;
    if (ctx_nodes > budget) budget = ctx_nodes;
  }
  return std::min(budget, kHttpJsonMaxCompletionNodes);
}

}  // namespace

size_t Server::prompt_byte_limit() const {
  const int max_ctx = be_.max_context();
  if (max_ctx > 0) return std::min(cfg_.max_body_bytes, (size_t)max_ctx * 32);
  return cfg_.max_prompt_bytes;
}

bool Server::handle_tokenize(int fd, const HttpRequest& rq, bool keep_alive, const std::string& cors_hdrs) {
  const int wto = cfg_.write_timeout_ms;
  if (!is_json_content_type(rq.header("content-type"))) {
    return send_response(fd, 415, error_json("Content-Type must be application/json"), keep_alive, cors_hdrs, wto);
  }
  Value body;
  std::string err;
  if (!json::parse(rq.body, body, &err, http_json_parse_options()) || !body.is_object())
    return send_response(fd, 400, error_json("invalid JSON body: " + err), keep_alive, cors_hdrs, wto);

  const Value* msgs = body.find("messages");
  const Value* content = body.find("content");
  const bool has_msgs = msgs && !msgs->is_null();
  const bool has_content = content && !content->is_null();
  if (has_msgs && has_content)
    return send_response(fd, 400, error_json("specify either 'messages' or 'content', not both"), keep_alive, cors_hdrs, wto);
  if (!has_msgs && !has_content)
    return send_response(fd, 400, error_json("request must include either 'messages' or 'content'"), keep_alive, cors_hdrs, wto);

  const bool return_tokens = body["return_tokens"].as_bool(false);
  std::vector<int32_t> ids;
  std::vector<Value> image_blocks;
  std::vector<int> image_token_counts;
  int32_t img_tok_id = -1;
  long long image_tokens = 0;
  const size_t max_prompt = prompt_byte_limit();
  if (has_msgs) {
    chat::Options opt;
    std::string prompt;
    if (!chat::format_request(std::move(body), prompt, &err, &opt, &image_blocks))
      return send_response(fd, 400, error_json(err), keep_alive, cors_hdrs, wto);
    if (prompt.size() > max_prompt) {
      return send_response(fd, 413,
                           error_json("prompt too large (" + std::to_string(prompt.size()) +
                                      " bytes > max " + std::to_string(max_prompt) + ")"),
                           keep_alive, cors_hdrs, wto);
    }
    ids = tok_.encode(prompt, true, false);
    if (!image_blocks.empty()) {
      const BackendCapabilities caps = be_.capabilities();
      if (!caps.vision_loaded) {
        return send_response(
            fd, 400,
            error_json("vision projector (mmproj) is not loaded; place mmproj-*.gguf in the model folder or set MACSEEK_MMPROJ"),
            keep_alive, cors_hdrs, wto);
      }
      if (caps.max_images_per_request > 0 && (int)image_blocks.size() > caps.max_images_per_request) {
        return send_response(
            fd, 413,
            error_json("too many images in request (" + std::to_string(image_blocks.size()) +
                       " > max " + std::to_string(caps.max_images_per_request) + ")"),
            keep_alive, cors_hdrs, wto);
      }
      img_tok_id = tok_.find_token("<｜deepseek_image｜>");
      size_t n_ph = 0;
      if (img_tok_id >= 0) {
        for (int32_t id : ids) if (id == img_tok_id) n_ph++;
      }
      if (n_ph != image_blocks.size()) {
        return send_response(
            fd, 400,
            error_json("image placeholder count mismatch (" + std::to_string(n_ph) + " placeholders vs " +
                       std::to_string(image_blocks.size()) + " image blocks)"),
            keep_alive, cors_hdrs, wto);
      }
      const size_t max_image_bytes = caps.max_image_bytes > 0 ? caps.max_image_bytes : (32ull << 20);
      uint64_t rem_pixels = caps.max_request_pixels;
      image_token_counts.reserve(image_blocks.size());
      for (const Value& block : image_blocks) {
        int w = 0, h = 0;
        const int dim_rc = extract_explicit_image_dims(block, w, h, &err);
        if (dim_rc < 0)
          return send_response(fd, 400, error_json(err), keep_alive, cors_hdrs, wto);
        if (dim_rc == 0) {
          std::vector<uint8_t> raw;
          bool over_budget = false;
          if (!extract_inline_image_bytes(block, max_image_bytes, raw, &err, &over_budget)) {
            return send_response(fd, over_budget ? 413 : 400, error_json(err), keep_alive, cors_hdrs, wto);
          }
          int status = 400;
          if (!be_.inspect_image_header(raw.data(), raw.size(), w, h, &err, &status)) {
            const int code = (status >= 400 && status < 500) ? status : 400;
            return send_response(fd, code, error_json(err), keep_alive, cors_hdrs, wto);
          }
        }
        if ((caps.max_image_edge > 0 && (w > caps.max_image_edge || h > caps.max_image_edge)) ||
            (caps.max_image_pixels > 0 && (uint64_t)w > caps.max_image_pixels / (uint64_t)h)) {
          return send_response(
              fd, 413,
              error_json("image dimensions (" + std::to_string(w) + "x" + std::to_string(h) +
                         ") exceed vision budget (" + std::to_string(caps.max_image_edge) + " max edge, " +
                         std::to_string(caps.max_image_pixels) + " max pixels)"),
              keep_alive, cors_hdrs, wto);
        }
        if (caps.max_request_pixels > 0) {
          const uint64_t px = (uint64_t)w * (uint64_t)h;
          if (px > rem_pixels) {
            return send_response(
                fd, 413,
                error_json("total image pixels in request exceed vision budget (" +
                           std::to_string(caps.max_request_pixels) + " max pixels)"),
                keep_alive, cors_hdrs, wto);
          }
          rem_pixels -= px;
        }
        int n_tokens = 0;
        int status = 400;
        if (!be_.count_image_tokens(w, h, n_tokens, &err, &status)) {
          const int code = (status >= 400 && status < 500) ? status : 400;
          return send_response(fd, code, error_json(err), keep_alive, cors_hdrs, wto);
        }
        if (n_tokens < 1) n_tokens = 1;
        image_token_counts.push_back(n_tokens);
        image_tokens += (long long)n_tokens;
      }
    }
  } else {
    if (!content->is_string())
      return send_response(fd, 400, error_json("'content' must be a string"), keep_alive, cors_hdrs, wto);
    if (content->str().size() > max_prompt) {
      return send_response(fd, 413,
                           error_json("prompt too large (" + std::to_string(content->str().size()) +
                                      " bytes > max " + std::to_string(max_prompt) + ")"),
                           keep_alive, cors_hdrs, wto);
    }
    const bool parse_special = body["parse_special"].as_bool(true);
    const bool add_special = body["add_special"].as_bool(false);
    ids = tok_.encode(content->str(), parse_special, add_special);
  }

  const long long count = (long long)ids.size() + image_tokens - (long long)image_blocks.size();
  if (return_tokens && !image_blocks.empty()) {
    std::vector<int32_t> expanded;
    expanded.reserve((size_t)count);
    size_t img_idx = 0;
    for (int32_t id : ids) {
      if (id == img_tok_id) {
        expanded.insert(expanded.end(), (size_t)image_token_counts[img_idx++], img_tok_id);
      } else {
        expanded.push_back(id);
      }
    }
    ids = std::move(expanded);
  }
  const long long ctx_max = (long long)be_.max_context();
  const long long remaining = ctx_max > 0 ? std::max<long long>(0, ctx_max - count) : 0;

  std::string resp;
  resp.reserve(160 + (return_tokens ? (size_t)count * 8 : 0));
  auto append_int = [&](auto v) {
    char buf[32];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) resp.append(buf, (size_t)(ptr - buf));
  };

  resp += "{\"count\": ";
  append_int(count);
  resp += ", \"context_max\": ";
  append_int(ctx_max);
  resp += ", \"remaining\": ";
  append_int(remaining);
  if (!image_blocks.empty()) {
    resp += ", \"image_tokens\": ";
    append_int(image_tokens);
  }
  if (return_tokens) {
    resp += ", \"tokens\": [";
    for (size_t i = 0; i < ids.size(); i++) {
      if (i) resp += ", ";
      append_int(ids[i]);
    }
    resp += ']';
  }
  resp += '}';
  return send_response(fd, 200, resp, keep_alive, cors_hdrs, wto);
}

bool Server::handle_chat(int fd, const HttpRequest& rq, bool& keep_alive, const std::string& cors_hdrs) {
  const int wto = cfg_.write_timeout_ms;
  if (!is_json_content_type(rq.header("content-type"))) {
    return send_response(fd, 415, error_json("Content-Type must be application/json"), keep_alive, cors_hdrs, wto);
  }
  Value body;
  std::string err;
  if (!json::parse(rq.body, body, &err, http_json_parse_options()) || !body.is_object())
    return send_response(fd, 400, error_json("invalid JSON body: " + err), keep_alive, cors_hdrs, wto);
  bool stream = false;
  bool include_usage = false;
  std::string stream_err;
  const bool stream_ok = parse_stream_options(body, stream, include_usage, stream_err);
  GenParams gp;
  std::string params_err;
  const bool params_ok = stream_ok && parse_params(body, cfg_.default_max_tokens, tok_.n_vocab(), gp, &params_err);
  std::vector<std::string> stops;
  std::string stop_err;
  const bool stop_ok = params_ok && parse_stop(body, stops, &stop_err);

  chat::Options opt;
  std::string prompt;
  std::vector<Value> image_blocks;
  if (!chat::format_request(std::move(body), prompt, &err, &opt, &image_blocks))
    return send_response(fd, 400, error_json(err), keep_alive, cors_hdrs, wto);
  const size_t max_prompt = prompt_byte_limit();
  if (prompt.size() > max_prompt) {
    return send_response(fd, 413,
                         error_json("prompt too large (" + std::to_string(prompt.size()) +
                                    " bytes > max " + std::to_string(max_prompt) + ")"),
                         keep_alive, cors_hdrs, wto);
  }
  const bool thinking = opt.thinking_mode == "thinking";
  constexpr std::string_view kAssistantMarker = "<｜Assistant｜>";
  const size_t last_assistant = prompt.rfind(kAssistantMarker);
  const bool prompt_closed_think =
      last_assistant != std::string::npos &&
      prompt.find(chat::kThinkEnd, last_assistant + kAssistantMarker.size()) != std::string::npos;
  const bool expect_think_end = thinking && last_assistant != std::string::npos && !prompt_closed_think;
  if (!stream_ok)
    return send_response(fd, 400, error_json(stream_err), keep_alive, cors_hdrs, wto);
  if (!params_ok)
    return send_response(fd, 400, error_json(params_err), keep_alive, cors_hdrs, wto);
  if (!stop_ok)
    return send_response(fd, 400, error_json(stop_err), keep_alive, cors_hdrs, wto);
  std::vector<int32_t> raw_ids = tok_.encode(prompt, true, false);
  std::vector<int32_t> ids;
  if (!image_blocks.empty()) {
    int status = 400;
    if (!be_.prepare_images(image_blocks, raw_ids, ids, gp.images, &err, &status)) {
      const int code = (status >= 400 && status < 500) ? status : 400;
      return send_response(fd, code, error_json(err), keep_alive, cors_hdrs, wto);
    }
  } else {
    ids = std::move(raw_ids);
  }
  if (ids.empty())
    return send_response(fd, 400, error_json("prompt must not be empty"), keep_alive, cors_hdrs, wto);
  const int max_ctx = be_.max_context();
  if (max_ctx > 0 && ids.size() >= (size_t)max_ctx)
    return send_response(fd, 400,
                         error_json("prompt of " + std::to_string(ids.size()) + " tokens exceeds maximum context length (" +
                                    std::to_string(max_ctx) + ")",
                                    "invalid_request_error", "context_length_exceeded"),
                         keep_alive, cors_hdrs, wto);

  const std::string req_suffix = next_request_suffix();
  const std::string id = "chatcmpl-" + req_suffix;
  const long long created = (long long)time(nullptr);
  const std::string think_start(chat::kThinkStart);
  const std::string think_end(chat::kThinkEnd);
  const std::string tc_marker = std::string("\n\n<") + chat::kDsml + " calls>";

  TextStream ts(tok_, std::move(stops));
  // Streaming state: phase 0 = reasoning (thinking mode, until </think>), 1 = content, 2 = tool-call block.
  int phase = expect_think_end ? 0 : 1;
  bool leading_think_checked = !expect_think_end;
  size_t reason_start = 0;   // byte offset in ts.text where reasoning begins
  bool has_think_end = false;
  size_t think_end_pos = 0;  // byte offset in ts.text where </think> starts
  size_t content_start = 0;  // byte offset in ts.text where content begins
  int n_gen = 0;
  SseWriter sse(fd, cfg_.sse_max_queued_chunks, cfg_.sse_max_queued_bytes, effective_sse_timeout_ms(cfg_),
                cfg_.sse_keepalive_ms);
  auto chunk_json = [&](const Value& delta, const Value& finish) {
    Value ch = Value::object();
    ch.set("id", Value(id));
    ch.set("object", Value("chat.completion.chunk"));
    ch.set("created", Value(created));
    ch.set("model", Value(cfg_.model_name));
    Value choice = Value::object();
    choice.set("index", Value(0));
    choice.set("delta", delta);
    choice.set("finish_reason", finish);
    Value choices = Value::array();
    choices.push_back(std::move(choice));
    ch.set("choices", std::move(choices));
    return ch.dump();
  };
  auto send_delta = [&](const char* key, const std::string& s) {
    if (s.empty()) return true;
    Value d = Value::object();
    d.set(key, Value(s));
    return sse.event(chunk_json(d, Value()));
  };
  // release newly safe text as reasoning/content deltas
  auto pump = [&](bool final) {
    size_t end = ts.safe_end(final);
    if (phase == 0) {
      if (!leading_think_checked) {
        if (ts.text.size() < think_start.size()) {
          if (!final && think_start.compare(0, ts.text.size(), ts.text) == 0) return;
          leading_think_checked = true;
        } else if (ts.text.compare(0, think_start.size(), think_start) == 0) {
          if (end < think_start.size() && !final) return;
          reason_start = think_start.size();
          ts.emitted = std::max(ts.emitted, reason_start);
          leading_think_checked = true;
        } else {
          leading_think_checked = true;
        }
      }
      const size_t scan_from =
          std::max(reason_start, ts.emitted > think_end.size() ? ts.emitted - think_end.size() : size_t(0));
      size_t m = ts.text.find(think_end, scan_from);
      if (m != std::string::npos) {
        has_think_end = true;
        think_end_pos = m;
        content_start = m + think_end.size();
        phase = 1;
      } else {
        size_t reason_end = end;
        if (!final) {
          size_t k = TextStream::partial_suffix(ts.text, std::max(reason_start, ts.emitted), think_end);
          reason_end = std::min(reason_end, TextStream::utf8_floor(ts.text, ts.text.size() - k, ts.emitted));
        }
        if (reason_end > ts.emitted) {
          send_delta("reasoning_content", ts.text.substr(ts.emitted, reason_end - ts.emitted));
          ts.emitted = reason_end;
        }
        return;
      }
    }
    if (phase == 1) {
      if (has_think_end) {
        // Flush any reasoning tail that was held back for a stop string spanning </think>,
        // without emitting the </think> marker itself or advancing past it while a spanning
        // stop prefix could still match.
        const size_t reason_end = std::min(end, think_end_pos);
        if (reason_end > ts.emitted) {
          send_delta("reasoning_content", ts.text.substr(ts.emitted, reason_end - ts.emitted));
          ts.emitted = reason_end;
        }
        if (end < content_start) return;
        if (ts.emitted < content_start) ts.emitted = content_start;
      }
      // hold back anything that could start the tool-call marker
      content_start = std::min(content_start, ts.text.size());
      const size_t scan_from =
          std::max(content_start, ts.emitted > tc_marker.size() ? ts.emitted - tc_marker.size() : size_t(0));
      size_t m = ts.text.find(tc_marker, scan_from);
      if (m != std::string::npos) {
        const size_t emit_end = std::min(m, end);
        if (emit_end > ts.emitted) {
          send_delta("content", ts.text.substr(ts.emitted, emit_end - ts.emitted));
          ts.emitted = emit_end;
        }
        if (m <= end || final) {
          ts.emitted = std::max(ts.emitted, m);
          phase = 2;
        }
        return;
      }
      if (!final) {  // hold back a tail that could still become the tool-call marker
        size_t k = TextStream::partial_suffix(ts.text, ts.emitted, tc_marker);
        end = std::min(end, TextStream::utf8_floor(ts.text, ts.text.size() - k, ts.emitted));
      }
      if (end > ts.emitted) { send_delta("content", ts.text.substr(ts.emitted, end - ts.emitted)); ts.emitted = end; }
    }
  };

  if (stream) {
    const bool chunked = (rq.version == "HTTP/1.1");
    if (!chunked) keep_alive = false;
    if (!sse.begin(keep_alive, cors_hdrs, chunked)) return false;
    Value d = Value::object();
    d.set("role", Value("assistant"));
    d.set("content", Value(""));
    if (!sse.event(chunk_json(d, Value()))) return sse.end();
  }

  bool skipped = false;
  bool shutdown_aborted = false;
  Finish fin = Finish::Cancelled;
  GenStats stats;
  GenError gen_err;
  {
    std::lock_guard<std::mutex> lk(gen_mu_);
    if (stopping_.load(std::memory_order_relaxed)) {
      skipped = true;
      shutdown_aborted = true;
    } else if (stream && !sse.ok()) {
      skipped = true;
    } else {
      fin = be_.generate(ids, gp, [&](int32_t tok) {
        if (stopping_.load(std::memory_order_relaxed)) {
          shutdown_aborted = true;
          return false;
        }
        if (tok_.is_eog(tok)) return true;  // do not render EOS; backend returns Stop
        n_gen++;
        bool go = ts.push(tok);
        if (stream) pump(false);
        if (stream && !sse.ok()) return false;
        return go;
      });
      stats = be_.last_stats();
      if (fin == Finish::Error) gen_err = be_.last_error();
    }
  }
  if (skipped) {
    if (stream) {
      if (shutdown_aborted && sse.ok()) {
        sse.event(error_json("server shutting down", "server_error", "server_shutdown"));
      }
      return sse.end();
    }
    return false;
  }
  if (fin == Finish::Error) {
    int status = 500;
    std::string payload = format_gen_error(gen_err, status);
    if (stream) {
      sse.event(payload);
      return sse.end();
    }
    return send_response(fd, status, payload, keep_alive, cors_hdrs, wto);
  }
  if (shutdown_aborted || (fin == Finish::Cancelled && !ts.stopped && stopping_.load(std::memory_order_relaxed))) {
    if (stream) {
      if (sse.ok()) {
        sse.event(error_json("server shutting down", "server_error", "server_shutdown"));
      }
      return sse.end();
    }
    return false;
  }
  if (stream && !sse.ok()) return sse.end();
  ts.finish();
  if (ts.stopped && fin == Finish::Cancelled) fin = Finish::Stop;

  // final parse of the whole reply (reasoning / content / tool calls)
  chat::Reply rep = chat::parse_reply(ts.text, expect_think_end);
  const bool has_tc = rep.tool_calls.size() > 0;

  if (stream) {
    if (!sse.ok()) return sse.end();
    pump(true);
    if (phase == 2) {
      if (has_tc) {
        Value tcs = Value::array();
        int idx = 0;
        for (const Value& tc : rep.tool_calls.arr()) {
          Value t = tc;
          t.set("index", Value(idx));
          t.set("id", Value("call_" + req_suffix + "_" + std::to_string(idx)));
          idx++;
          tcs.push_back(std::move(t));
        }
        Value d = Value::object();
        d.set("tool_calls", std::move(tcs));
        sse.event(chunk_json(d, Value()));
      } else if (ts.emitted < ts.text.size()) {
        send_delta("content", ts.text.substr(ts.emitted));  // malformed DSML: plain content
      }
    }
    {
      Value ch = Value::object();
      ch.set("id", Value(id));
      ch.set("object", Value("chat.completion.chunk"));
      ch.set("created", Value(created));
      ch.set("model", Value(cfg_.model_name));
      Value choice = Value::object();
      choice.set("index", Value(0));
      choice.set("delta", Value::object());
      choice.set("finish_reason", Value(finish_str(fin, has_tc)));
      Value choices = Value::array();
      choices.push_back(std::move(choice));
      ch.set("choices", std::move(choices));
      ch.set("timings", timings_json(stats));
      sse.event(ch.dump());
    }
    if (include_usage) {
      Value u = Value::object();
      u.set("prompt_tokens", Value((long long)ids.size()));
      u.set("completion_tokens", Value(n_gen));
      u.set("total_tokens", Value((long long)ids.size() + n_gen));
      Value ch = Value::object();
      ch.set("id", Value(id));
      ch.set("object", Value("chat.completion.chunk"));
      ch.set("created", Value(created));
      ch.set("model", Value(cfg_.model_name));
      ch.set("choices", Value::array());
      ch.set("usage", std::move(u));
      sse.event(ch.dump());
    }
    return sse.end();
  }

  Value msg = Value::object();
  msg.set("role", Value("assistant"));
  msg.set("content", Value(rep.content));
  if (thinking) msg.set("reasoning_content", Value(rep.reasoning));
  if (has_tc) {
    Value tcs = Value::array();
    int idx = 0;
    for (const Value& tc : rep.tool_calls.arr()) {
      Value t = Value::object();
      t.set("id", Value("call_" + req_suffix + "_" + std::to_string(idx++)));
      t.set("type", Value("function"));
      t.set("function", tc["function"]);
      tcs.push_back(std::move(t));
    }
    msg.set("tool_calls", std::move(tcs));
  }
  Value choice = Value::object();
  choice.set("index", Value(0));
  choice.set("message", std::move(msg));
  choice.set("finish_reason", Value(finish_str(fin, has_tc)));
  Value choices = Value::array();
  choices.push_back(std::move(choice));
  Value u = Value::object();
  u.set("prompt_tokens", Value((long long)ids.size()));
  u.set("completion_tokens", Value(n_gen));
  u.set("total_tokens", Value((long long)ids.size() + n_gen));
  Value r = Value::object();
  r.set("id", Value(id));
  r.set("object", Value("chat.completion"));
  r.set("created", Value(created));
  r.set("model", Value(cfg_.model_name));
  r.set("choices", std::move(choices));
  r.set("usage", std::move(u));
  r.set("timings", timings_json(stats));
  return send_response(fd, 200, r.dump(), keep_alive, cors_hdrs, wto);
}

bool Server::handle_completion(int fd, const HttpRequest& rq, bool& keep_alive, const std::string& cors_hdrs) {
  const int wto = cfg_.write_timeout_ms;
  if (!is_json_content_type(rq.header("content-type"))) {
    return send_response(fd, 415, error_json("Content-Type must be application/json"), keep_alive, cors_hdrs, wto);
  }
  Value body;
  std::string err;
  if (!json::parse(rq.body, body, &err, http_json_parse_options(completion_json_max_nodes(be_.max_context()))) ||
      !body.is_object())
    return send_response(fd, 400, error_json("invalid JSON body: " + err), keep_alive, cors_hdrs, wto);
  std::vector<std::vector<int32_t>> prompts;
  const Value& pr = body["prompt"];
  const int32_t n_vocab = tok_.n_vocab();
  const size_t max_prompt = prompt_byte_limit();
  auto parse_token_array = [&](const Value& arr, std::vector<int32_t>& out, std::string& msg) -> bool {
    if (!arr.is_array() || arr.arr().empty()) {
      msg = "prompt must not be empty";
      return false;
    }
    out.clear();
    out.reserve(arr.size());
    for (const Value& v : arr.arr()) {
      int32_t tid = 0;
      if (n_vocab <= 0 || !v.try_as_int<int32_t>(tid, 0, n_vocab - 1)) {
        msg = "prompt token id must be an integer in [0, " + std::to_string(n_vocab) + ")";
        return false;
      }
      out.push_back(tid);
    }
    return true;
  };
  if (pr.is_string()) {
    if (pr.str().size() > max_prompt) {
      return send_response(fd, 413,
                           error_json("prompt too large (" + std::to_string(pr.str().size()) +
                                      " bytes > max " + std::to_string(max_prompt) + ")"),
                           keep_alive, cors_hdrs, wto);
    }
    prompts.push_back(tok_.encode(pr.str(), true, false));
  } else if (pr.is_array() && !pr.arr().empty() && pr[0].is_number()) {
    std::vector<int32_t> ids;
    std::string tok_err;
    if (!parse_token_array(pr, ids, tok_err))
      return send_response(fd, 400, error_json(tok_err), keep_alive, cors_hdrs, wto);
    prompts.push_back(std::move(ids));
  } else if (pr.is_array() && !pr.arr().empty() && pr[0].is_string()) {
    if (cfg_.max_completion_batch > 0 && pr.size() > cfg_.max_completion_batch) {
      return send_response(fd, 400,
                           error_json("prompt batch size (" + std::to_string(pr.size()) +
                                      ") exceeds maximum (" + std::to_string(cfg_.max_completion_batch) + ")"),
                           keep_alive, cors_hdrs, wto);
    }
    for (const Value& item : pr.arr()) {
      if (!item.is_string()) {
        return send_response(fd, 400, error_json("prompt array elements must all be strings"),
                             keep_alive, cors_hdrs, wto);
      }
      if (item.str().size() > max_prompt) {
        return send_response(fd, 413,
                             error_json("prompt too large (" + std::to_string(item.str().size()) +
                                        " bytes > max " + std::to_string(max_prompt) + ")"),
                             keep_alive, cors_hdrs, wto);
      }
    }
    prompts.reserve(pr.size());
    for (const Value& item : pr.arr()) {
      prompts.push_back(tok_.encode(item.str(), true, false));
    }
  } else if (pr.is_array() && !pr.arr().empty() && pr[0].is_array()) {
    if (cfg_.max_completion_batch > 0 && pr.size() > cfg_.max_completion_batch) {
      return send_response(fd, 400,
                           error_json("prompt batch size (" + std::to_string(pr.size()) +
                                      ") exceeds maximum (" + std::to_string(cfg_.max_completion_batch) + ")"),
                           keep_alive, cors_hdrs, wto);
    }
    for (const Value& item : pr.arr()) {
      if (!item.is_array()) {
        return send_response(fd, 400, error_json("prompt array elements must all be token-id arrays"),
                             keep_alive, cors_hdrs, wto);
      }
    }
    prompts.reserve(pr.size());
    for (const Value& item : pr.arr()) {
      std::vector<int32_t> ids;
      std::string tok_err;
      if (!parse_token_array(item, ids, tok_err))
        return send_response(fd, 400, error_json(tok_err), keep_alive, cors_hdrs, wto);
      prompts.push_back(std::move(ids));
    }
  } else {
    return send_response(fd, 400,
                         error_json("prompt must be a string, an array of strings, an array of token ids, or an array of token-id arrays"),
                         keep_alive, cors_hdrs, wto);
  }
  GenParams gp;
  if (!parse_params(body, cfg_.default_max_tokens, n_vocab, gp, &err))
    return send_response(fd, 400, error_json(err), keep_alive, cors_hdrs, wto);
  std::vector<std::string> stops;
  if (!parse_stop(body, stops, &err))
    return send_response(fd, 400, error_json(err), keep_alive, cors_hdrs, wto);
  bool stream = false;
  bool include_usage = false;
  if (!parse_stream_options(body, stream, include_usage, err))
    return send_response(fd, 400, error_json(err), keep_alive, cors_hdrs, wto);
  const int max_ctx = be_.max_context();
  for (const auto& ids : prompts) {
    if (ids.empty())
      return send_response(fd, 400, error_json("prompt must not be empty"), keep_alive, cors_hdrs, wto);
    if (max_ctx > 0 && ids.size() >= (size_t)max_ctx)
      return send_response(fd, 400,
                           error_json("prompt of " + std::to_string(ids.size()) + " tokens exceeds maximum context length (" +
                                      std::to_string(max_ctx) + ")",
                                      "invalid_request_error", "context_length_exceeded"),
                           keep_alive, cors_hdrs, wto);
  }
  const std::string id = "cmpl-" + next_request_suffix();
  const long long created = (long long)time(nullptr);
  SseWriter sse(fd, cfg_.sse_max_queued_chunks, cfg_.sse_max_queued_bytes, effective_sse_timeout_ms(cfg_),
                cfg_.sse_keepalive_ms);
  auto make_choice = [](long long index, const std::string& text, const Value& finish) {
    Value c = Value::object();
    c.set("index", Value(index));
    c.set("text", Value(text));
    c.set("logprobs", Value());
    c.set("finish_reason", finish);
    return c;
  };
  auto chunk_json = [&](long long index, const std::string& text, const Value& finish) {
    Value choices = Value::array();
    choices.push_back(make_choice(index, text, finish));
    Value r = Value::object();
    r.set("id", Value(id));
    r.set("object", Value("text_completion"));
    r.set("created", Value(created));
    r.set("model", Value(cfg_.model_name));
    r.set("choices", std::move(choices));
    return r;
  };
  if (stream) {
    const bool chunked = (rq.version == "HTTP/1.1");
    if (!chunked) keep_alive = false;
    if (!sse.begin(keep_alive, cors_hdrs, chunked)) return false;
  }
  struct PromptResult {
    std::string text;
    Finish fin = Finish::Cancelled;
  };
  std::vector<PromptResult> results;
  if (!stream) results.reserve(prompts.size());
  bool aborted = false;
  bool shutdown_aborted = false;
  bool has_error = false;
  GenStats total_stats;
  GenError gen_err;
  long long total_prompt_tokens = 0;
  long long total_completion_tokens = 0;
  {
    std::lock_guard<std::mutex> lk(gen_mu_);
    for (size_t i = 0; i < prompts.size(); ++i) {
      if (stopping_.load(std::memory_order_relaxed)) {
        aborted = true;
        shutdown_aborted = true;
        break;
      }
      if (stream && !sse.ok()) {
        aborted = true;
        break;
      }
      const auto& ids = prompts[i];
      total_prompt_tokens += (long long)ids.size();
      TextStream ts(tok_, stops);
      auto pump = [&](bool final) {
        size_t end = ts.safe_end(final);
        if (end > ts.emitted) {
          sse.event(chunk_json((long long)i, ts.text.substr(ts.emitted, end - ts.emitted), Value()).dump());
          ts.emitted = end;
        }
      };
      Finish fin = be_.generate(ids, gp, [&](int32_t tok) {
        if (stopping_.load(std::memory_order_relaxed)) {
          shutdown_aborted = true;
          return false;
        }
        if (tok_.is_eog(tok)) return true;
        total_completion_tokens++;
        bool go = ts.push(tok);
        if (stream) {
          pump(false);
          if (!sse.ok()) return false;
        }
        return go;
      });
      const GenStats st = be_.last_stats();
      total_stats.prompt_n += st.prompt_n;
      total_stats.cached_n += st.cached_n;
      total_stats.prompt_ms += st.prompt_ms;
      total_stats.predicted_n += st.predicted_n;
      total_stats.predicted_ms += st.predicted_ms;
      if (fin == Finish::Error) {
        gen_err = be_.last_error();
        has_error = true;
        break;
      }
      if (shutdown_aborted || (fin == Finish::Cancelled && !ts.stopped && stopping_.load(std::memory_order_relaxed))) {
        shutdown_aborted = true;
        aborted = true;
        break;
      }
      if (stream && !sse.ok()) {
        aborted = true;
        break;
      }
      ts.finish();
      if (ts.stopped && fin == Finish::Cancelled) fin = Finish::Stop;
      if (stream) {
        pump(true);
        if (!sse.ok()) {
          aborted = true;
          break;
        }
        sse.event(chunk_json((long long)i, "", Value(finish_str(fin, false))).dump());
        if (!sse.ok()) {
          aborted = true;
          break;
        }
      } else {
        results.push_back({std::move(ts.text), fin});
      }
      if (stopping_.load(std::memory_order_relaxed)) {
        if (i + 1 < prompts.size()) {
          aborted = true;
          shutdown_aborted = true;
        }
        break;
      }
    }
  }
  if (has_error) {
    int status = 500;
    std::string payload = format_gen_error(gen_err, status);
    if (stream) {
      sse.event(payload);
      return sse.end();
    }
    return send_response(fd, status, payload, keep_alive, cors_hdrs, wto);
  }
  if (aborted) {
    if (stream) {
      if (shutdown_aborted && sse.ok()) {
        sse.event(error_json("server shutting down", "server_error", "server_shutdown"));
      }
      return sse.end();
    }
    return false;
  }
  if (stream) {
    if (include_usage) {
      Value u = Value::object();
      u.set("prompt_tokens", Value(total_prompt_tokens));
      u.set("completion_tokens", Value(total_completion_tokens));
      u.set("total_tokens", Value(total_prompt_tokens + total_completion_tokens));
      Value ch = Value::object();
      ch.set("id", Value(id));
      ch.set("object", Value("text_completion"));
      ch.set("created", Value(created));
      ch.set("model", Value(cfg_.model_name));
      ch.set("choices", Value::array());
      ch.set("usage", std::move(u));
      sse.event(ch.dump());
    }
    return sse.end();
  }
  Value choices = Value::array();
  for (size_t i = 0; i < results.size(); ++i) {
    choices.push_back(make_choice((long long)i, results[i].text, Value(finish_str(results[i].fin, false))));
  }
  Value r = Value::object();
  r.set("id", Value(id));
  r.set("object", Value("text_completion"));
  r.set("created", Value(created));
  r.set("model", Value(cfg_.model_name));
  r.set("choices", std::move(choices));
  Value u = Value::object();
  u.set("prompt_tokens", Value(total_prompt_tokens));
  u.set("completion_tokens", Value(total_completion_tokens));
  u.set("total_tokens", Value(total_prompt_tokens + total_completion_tokens));
  r.set("usage", std::move(u));
  r.set("timings", timings_json(total_stats));
  return send_response(fd, 200, r.dump(), keep_alive, cors_hdrs, wto);
}

bool slice_image_attachments(const std::vector<ImageAttachment>& images,
                             int seg_off, int seg_len, int model_dim,
                             std::vector<ds41::VlSpan>& out_spans,
                             std::string* err) {
  out_spans.clear();
  if (images.empty() || seg_len <= 0) return seg_len >= 0 && model_dim > 0;
  if (model_dim <= 0 || seg_off < 0) {
    if (err) *err = "invalid model_dim or segment bounds for image slice";
    return false;
  }
  const int64_t seg_start = (int64_t)seg_off;
  const int64_t seg_end = seg_start + (int64_t)seg_len;
  if (seg_end > (int64_t)INT_MAX) {
    if (err) *err = "segment bounds overflow int32 for image slice";
    return false;
  }
  const size_t dim = (size_t)model_dim;
  int64_t prev_end = 0;
  for (size_t idx = 0; idx < images.size(); idx++) {
    const auto& cur = images[idx];
    if (cur.start < 0 || cur.n_tokens <= 0 || !cur.embeds) {
      if (err) *err = "invalid ImageAttachment metadata or null embedding buffer";
      return false;
    }
    const int64_t cur_start = (int64_t)cur.start;
    const int64_t cur_end = cur_start + (int64_t)cur.n_tokens;
    if (cur_end > (int64_t)INT_MAX) {
      if (err) *err = "ImageAttachment span end exceeds INT_MAX";
      return false;
    }
    if (idx > 0 && cur_start < prev_end) {
      if (err) *err = "overlapping or unsorted ImageAttachment spans";
      return false;
    }
    prev_end = cur_end;
    if ((size_t)cur.n_tokens > cur.embeds_len / dim) {
      if (err) {
        *err = "image embedding buffer length (" + std::to_string(cur.embeds_len) +
               " floats) is smaller than attachment (" + std::to_string((size_t)cur.n_tokens * dim) + " floats)";
      }
      return false;
    }
    const int64_t lo = std::max(seg_start, cur_start);
    const int64_t hi = std::min(seg_end, cur_end);
    if (hi > lo) {
      const size_t row0 = (size_t)(lo - cur_start);
      const size_t sub_tokens = (size_t)(hi - lo);
      const size_t off = row0 * dim;
      const size_t rem = cur.embeds_len - off;
      if (sub_tokens > rem / dim) {
        if (err) *err = "image embedding slice exceeds attachment buffer length";
        return false;
      }
      out_spans.push_back(ds41::VlSpan{(int)(lo - seg_start), (int)(hi - lo), cur.embeds + off, rem});
    }
  }
  return true;
}

}  // namespace ms::server
