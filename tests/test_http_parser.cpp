// Standalone unit tests for strict RFC 9112 HTTP/1.1 request framing and header validation.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "server/http.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

static int g_fail = 0, g_pass = 0;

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

struct ParseResult {
  bool ok = false;
  int status = -1;
  server::ReadError err_kind = server::ReadError::None;
  std::string err;
  server::HttpRequest rq;
  std::string remaining_buf;
};

static ParseResult parse_raw(const std::string& raw,
                             size_t max_body = 64u << 20,
                             size_t max_header_bytes = 64u << 10,
                             size_t max_header_count = 128,
                             size_t max_request_line_bytes = 8u << 10) {
  int fds[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
  std::thread writer([wfd = fds[1], raw]() {
    if (!raw.empty()) server::send_all(wfd, raw.data(), raw.size());
    ::close(wfd);
  });
  ParseResult res;
  res.ok = server::read_request(fds[0], res.remaining_buf, res.rq, max_body, &res.err, &res.status,
                                max_header_bytes, max_header_count, max_request_line_bytes, {}, &res.err_kind);
  ::close(fds[0]);
  writer.join();
  return res;
}

static void test_valid_requests() {
  // HTTP/1.1 GET with query string, mixed-case headers, and OWS around values.
  {
    auto r = parse_raw("GET /v1/models?foo=bar&baz=1 HTTP/1.1\r\n"
                       "Host:   localhost:8080 \t\r\n"
                       "X-Custom-Token: \tvalue with spaces \t\r\n"
                       "Empty-Val:\r\n"
                       "\r\n");
    CHECK(r.ok);
    CHECK_EQ(r.status, 0);
    CHECK(r.err.empty());
    CHECK_EQ(r.rq.method, std::string("GET"));
    CHECK_EQ(r.rq.path, std::string("/v1/models"));
    CHECK_EQ(r.rq.query, std::string("foo=bar&baz=1"));
    CHECK_EQ(r.rq.version, std::string("HTTP/1.1"));
    CHECK_EQ(r.rq.header("host"), std::string("localhost:8080"));
    CHECK_EQ(r.rq.header("x-custom-token"), std::string("value with spaces"));
    CHECK_EQ(r.rq.header("empty-val"), std::string(""));
    CHECK(r.rq.body.empty());
  }

  // HTTP/1.0 POST with body.
  {
    auto r = parse_raw("POST /v1/completions HTTP/1.0\r\n"
                       "Content-Length: 11\r\n"
                       "\r\n"
                       "hello world");
    CHECK(r.ok);
    CHECK_EQ(r.rq.method, std::string("POST"));
    CHECK_EQ(r.rq.path, std::string("/v1/completions"));
    CHECK_EQ(r.rq.version, std::string("HTTP/1.0"));
    CHECK_EQ(r.rq.body, std::string("hello world"));
  }

  // Content-Length: 0 and multi-digit zero values.
  {
    auto r0 = parse_raw("POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n");
    CHECK(r0.ok);
    CHECK(r0.rq.body.empty());

    auto r000 = parse_raw("POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0000\r\n\r\n");
    CHECK(r000.ok);
    CHECK(r000.rq.body.empty());
  }

  // Zero headers is syntactically valid.
  {
    auto r = parse_raw("GET /health HTTP/1.0\r\n\r\n");
    CHECK(r.ok);
    CHECK_EQ(r.rq.path, std::string("/health"));
    CHECK(r.rq.headers.empty());
  }

  // RFC 9112 §3.2.2 absolute-form targets (http://, https://, mixed-case, IPv6, missing path, queries).
  {
    auto r = parse_raw("GET http://127.0.0.1:8080/v1/models?foo=bar&baz=1 HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n");
    CHECK(r.ok);
    CHECK_EQ(r.status, 0);
    CHECK_EQ(r.rq.path, std::string("/v1/models"));
    CHECK_EQ(r.rq.query, std::string("foo=bar&baz=1"));
    CHECK_EQ(r.rq.header("host"), std::string("127.0.0.1:8080"));
  }
  {
    auto r = parse_raw("POST https://example.com:8443/v1/chat/completions HTTP/1.1\r\nHost: example.com:8443\r\nContent-Length: 2\r\n\r\n{}");
    CHECK(r.ok);
    CHECK_EQ(r.rq.method, std::string("POST"));
    CHECK_EQ(r.rq.path, std::string("/v1/chat/completions"));
    CHECK(r.rq.query.empty());
    CHECK_EQ(r.rq.body, std::string("{}"));
  }
  {
    auto r1 = parse_raw("GET HTTP://localhost:8080/health HTTP/1.1\r\nHost: localhost:8080\r\n\r\n");
    CHECK(r1.ok);
    CHECK_EQ(r1.rq.path, std::string("/health"));
    CHECK(r1.rq.query.empty());

    auto r2 = parse_raw("GET HtTpS://localhost:8080/v1/health?x=1 HTTP/1.1\r\nHost: localhost:8080\r\n\r\n");
    CHECK(r2.ok);
    CHECK_EQ(r2.rq.path, std::string("/v1/health"));
    CHECK_EQ(r2.rq.query, std::string("x=1"));
  }
  {
    auto r = parse_raw("GET http://[::1]:8080/v1/models?a=1 HTTP/1.1\r\nHost: [::1]:8080\r\n\r\n");
    CHECK(r.ok);
    CHECK_EQ(r.rq.path, std::string("/v1/models"));
    CHECK_EQ(r.rq.query, std::string("a=1"));
  }
  {
    auto r1 = parse_raw("GET http://127.0.0.1:8080 HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n");
    CHECK(r1.ok);
    CHECK_EQ(r1.rq.path, std::string("/"));
    CHECK(r1.rq.query.empty());

    auto r2 = parse_raw("GET http://127.0.0.1:8080?a=1 HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n");
    CHECK(r2.ok);
    CHECK_EQ(r2.rq.path, std::string("/"));
    CHECK_EQ(r2.rq.query, std::string("a=1"));
  }
  {
    auto r = parse_raw("OPTIONS * HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n");
    CHECK(r.ok);
    CHECK_EQ(r.rq.method, std::string("OPTIONS"));
    CHECK_EQ(r.rq.path, std::string("*"));
    CHECK(r.rq.query.empty());
  }
  // RFC 9112 §3.2.2: absolute-form target authority overrides or populates Host header.
  {
    auto r1 = parse_raw("GET http://target.example:8080/health HTTP/1.1\r\nHost: ignored.example:9999\r\n\r\n");
    CHECK(r1.ok);
    CHECK_EQ(r1.rq.path, std::string("/health"));
    CHECK_EQ(r1.rq.header("host"), std::string("target.example:8080"));

    auto r2 = parse_raw("GET http://target.example:8080/health HTTP/1.0\r\n\r\n");
    CHECK(r2.ok);
    CHECK_EQ(r2.rq.path, std::string("/health"));
    CHECK_EQ(r2.rq.header("host"), std::string("target.example:8080"));

    auto r3 = parse_raw("GET http://[::1]:8080/v1/models HTTP/1.1\r\nHost: other.example\r\n\r\n");
    CHECK(r3.ok);
    CHECK_EQ(r3.rq.path, std::string("/v1/models"));
    CHECK_EQ(r3.rq.header("host"), std::string("[::1]:8080"));

    auto r4 = parse_raw("GET http://[::1]/health HTTP/1.1\r\nHost: other.example\r\n\r\n");
    CHECK(r4.ok);
    CHECK_EQ(r4.rq.path, std::string("/health"));
    CHECK_EQ(r4.rq.header("host"), std::string("[::1]"));
  }
}

static void test_keepalive_pipelining_and_eof() {
  // Two pipelined requests in a single write, followed by clean idle keep-alive EOF.
  int fds[2];
  CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
  const std::string wire =
      "POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: 3\r\n\r\nabc"
      "GET /b HTTP/1.1\r\nHost: x\r\n\r\n";
  server::send_all(fds[1], wire.data(), wire.size());
  ::close(fds[1]);

  std::string buf;
  server::HttpRequest rq;
  std::string err;
  int status = -1;

  CHECK(server::read_request(fds[0], buf, rq, 1024, &err, &status));
  CHECK_EQ(rq.method, std::string("POST"));
  CHECK_EQ(rq.path, std::string("/a"));
  CHECK_EQ(rq.body, std::string("abc"));

  CHECK(server::read_request(fds[0], buf, rq, 1024, &err, &status));
  CHECK_EQ(rq.method, std::string("GET"));
  CHECK_EQ(rq.path, std::string("/b"));
  CHECK(rq.body.empty());

  // Idle EOF: silent close (status == 0, err == "").
  CHECK(!server::read_request(fds[0], buf, rq, 1024, &err, &status));
  CHECK_EQ(status, 0);
  CHECK(err.empty());
  ::close(fds[0]);

  // Valid small header followed by a large pipelined body exceeding max_header_bytes must NOT trigger 431.
  {
    const std::string body(512, 'x');
    const std::string req =
        "POST /big HTTP/1.1\r\nHost: a\r\nContent-Length: 512\r\n\r\n" + body;
    auto r = parse_raw(req, /*max_body=*/1024, /*max_header_bytes=*/64);
    CHECK(r.ok);
    CHECK_EQ(r.rq.body.size(), (size_t)512);
  }

  // Connection closed mid-headers -> 400.
  {
    auto r = parse_raw("GET /health HTTP/1.1\r\nHost: x\r\n");
    CHECK(!r.ok);
    CHECK_EQ(r.status, 400);
    CHECK(!r.err.empty());
  }

  // Connection closed mid-body -> 400.
  {
    auto r = parse_raw("POST /health HTTP/1.1\r\nContent-Length: 10\r\n\r\n12345");
    CHECK(!r.ok);
    CHECK_EQ(r.status, 400);
    CHECK(!r.err.empty());
  }
}

static void test_framing_smuggling_and_te() {
  // Duplicate Content-Length (same or different values) -> 400.
  {
    auto r1 = parse_raw("POST / HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\nhello");
    CHECK(!r1.ok);
    CHECK_EQ(r1.status, 400);

    auto r2 = parse_raw("POST / HTTP/1.1\r\nContent-Length: 5\r\ncontent-length: 10\r\n\r\nhello");
    CHECK(!r2.ok);
    CHECK_EQ(r2.status, 400);
  }

  // Duplicate Transfer-Encoding -> 400.
  {
    auto r = parse_raw("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: identity\r\n\r\n");
    CHECK(!r.ok);
    CHECK_EQ(r.status, 400);
  }

  // Combined Content-Length + Transfer-Encoding (both orders) -> 400.
  {
    auto r1 = parse_raw("POST / HTTP/1.1\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\nhello");
    CHECK(!r1.ok);
    CHECK_EQ(r1.status, 400);

    auto r2 = parse_raw("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\nhello");
    CHECK(!r2.ok);
    CHECK_EQ(r2.status, 400);
  }

  // Duplicate Host header (same or mixed case) -> 400.
  {
    auto r1 = parse_raw("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(!r1.ok);
    CHECK_EQ(r1.status, 400);

    auto r2 = parse_raw("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nhost: evil.example\r\n\r\n");
    CHECK(!r2.ok);
    CHECK_EQ(r2.status, 400);
  }

  // Missing Host header on HTTP/1.1 -> 400 (HTTP/1.0 remains allowed by parser).
  {
    auto r1 = parse_raw("GET /health HTTP/1.1\r\n\r\n");
    CHECK(!r1.ok);
    CHECK_EQ(r1.status, 400);

    auto r2 = parse_raw("GET /health HTTP/1.0\r\n\r\n");
    CHECK(r2.ok);
  }

  // Single Transfer-Encoding: chunked is supported on HTTP/1.1; other codings -> 501; empty or HTTP/1.0 -> 400.
  {
    auto r1 = parse_raw("POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
    CHECK(r1.ok);
    CHECK(r1.rq.chunked);
    CHECK(r1.rq.body.empty());

    auto r2 = parse_raw("POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: gzip\r\n\r\n");
    CHECK(!r2.ok);
    CHECK_EQ(r2.status, 501);

    auto r3 = parse_raw("POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: gzip, chunked\r\n\r\n");
    CHECK(!r3.ok);
    CHECK_EQ(r3.status, 501);

    auto r4 = parse_raw("POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: \r\n\r\n");
    CHECK(!r4.ok);
    CHECK_EQ(r4.status, 400);

    auto r5 = parse_raw("POST / HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
    CHECK(!r5.ok);
    CHECK_EQ(r5.status, 400);
  }
}

static void test_content_length_validation() {
  const char* bad_cls[] = {
      "",
      "-1",
      "-5",
      "+5",
      "10abc",
      "abc",
      "5, 5",
      "5 5",
      "0x10",
      "99999999999999999999999999999999",
  };
  for (const char* cl : bad_cls) {
    std::string req = std::string("POST / HTTP/1.1\r\nContent-Length: ") + cl + "\r\n\r\n";
    auto r = parse_raw(req);
    CHECK(!r.ok);
    CHECK_EQ(r.status, 400);
  }

  // Oversized body -> 413.
  {
    auto r = parse_raw("POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 101\r\n\r\n", /*max_body=*/100);
    CHECK(!r.ok);
    CHECK_EQ(r.status, 413);
  }

  // Overflow guard on body_start + clen when max_body == SIZE_MAX -> 413.
  {
    std::string huge = std::to_string(std::numeric_limits<size_t>::max());
    auto r = parse_raw("POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + huge + "\r\n\r\n",
                       /*max_body=*/std::numeric_limits<size_t>::max());
    CHECK(!r.ok);
    CHECK_EQ(r.status, 413);
  }
}

static void test_request_line_validation() {
  const std::vector<std::string> bad_lines = {
      "GET /",                       // missing version
      "GET / HTTP/1.1 extra",        // extra space/token
      " GET / HTTP/1.1",             // leading space
      "GET / HTTP/1.1 ",             // trailing space
      "GET  / HTTP/1.1",             // double space
      "GET  HTTP/1.1",               // empty target
      "G@T / HTTP/1.1",              // non-token method
      "GET\t/ HTTP/1.1",             // tab instead of space
      "GET /foo\tbar HTTP/1.1",      // tab in target
      "GET / HTTP/2.0",              // unsupported version
      "GET / HTTP/0.9",              // unsupported version
      "GET / HTTP/1.1x",             // trailing char in version
      "GET / HTTP/1.1\r",            // bare CR
      "GET / HTTP/1.1\n",            // bare LF
      std::string("GET /\0foo HTTP/1.1", 18),  // embedded NUL
      "GET http:// HTTP/1.1",                    // empty authority
      "GET http:///health HTTP/1.1",             // empty authority with path
      "GET https:///v1/models HTTP/1.1",         // empty authority (https)
      "GET http://?a=1 HTTP/1.1",                // empty authority with query
      "GET http://#frag HTTP/1.1",               // fragment in authority
      "GET ftp://127.0.0.1:8080/health HTTP/1.1",  // unsupported scheme
      "GET ws://127.0.0.1:8080/health HTTP/1.1",   // unsupported scheme
      "GET http:/health HTTP/1.1",               // malformed scheme
      "GET http:health HTTP/1.1",                // malformed scheme
      "GET health HTTP/1.1",                     // non-origin relative target
      "GET ?a=1 HTTP/1.1",                       // query without path
      "OPTIONS *?a=1 HTTP/1.1",                  // asterisk-form with query
      "GET http://user@127.0.0.1:8080/health HTTP/1.1",        // userinfo rejected
      "GET http://user:pass@127.0.0.1:8080/health HTTP/1.1",   // user:pass rejected
      "GET http://@127.0.0.1/health HTTP/1.1",                 // bare @ userinfo rejected
      "GET http://:8080/health HTTP/1.1",                      // empty host with port
      "GET http://127.0.0.1:/health HTTP/1.1",                 // empty port
      "GET http://127.0.0.1:abc/health HTTP/1.1",              // non-numeric port
      "GET http://127.0.0.1:0/health HTTP/1.1",                // port 0 out of range
      "GET http://127.0.0.1:65536/health HTTP/1.1",            // port > 65535 out of range
      "GET http://127.0.0.1:999999/health HTTP/1.1",           // huge port
      "GET http://[::1/health HTTP/1.1",                       // unclosed IPv6 bracket
      "GET http://::1]/health HTTP/1.1",                       // unopened IPv6 bracket
      "GET http://[]/health HTTP/1.1",                         // empty IPv6 literal
      "GET http://[::1]extra/health HTTP/1.1",                 // trailing junk after IPv6
      "GET http://[::1]:abc/health HTTP/1.1",                  // bad IPv6 port
      "GET http://[::1]:65536/health HTTP/1.1",                // IPv6 port out of range
      "GET http://[not-ipv6]/health HTTP/1.1",                 // invalid IPv6 address
      "GET http://::1/health HTTP/1.1",                        // unbracketed IPv6
      "GET http://host[1]/health HTTP/1.1",                    // stray bracket in host
  };
  for (const auto& line : bad_lines) {
    auto r = parse_raw(line + "\r\nHost: x\r\n\r\n");
    CHECK(!r.ok);
    CHECK_EQ(r.status, 400);
  }
}

static void test_header_validation() {
  const std::vector<std::string> bad_headers = {
      "NoColonHeader",                   // missing ':'
      "Content-Length : 0",              // space before ':'
      "Content-Length\t: 0",             // tab before ':'
      " Host: x",                        // leading space / obs-fold
      "\tHost: x",                       // leading tab / obs-fold
      ": value",                         // empty header name
      "Bad Name: value",                 // space in header name
      "Bad@Name: value",                 // non-token char in header name
      "Host: x\rEvil: y",                // bare CR
      "Host: x\nEvil: y",                // bare LF
      std::string("Host: x\0y", 10),     // embedded NUL
  };
  for (const auto& hdr : bad_headers) {
    auto r = parse_raw("GET / HTTP/1.1\r\n" + hdr + "\r\n\r\n");
    CHECK(!r.ok);
    CHECK_EQ(r.status, 400);
  }
}

static void test_header_caps() {
  // Exact max_request_line_bytes accepted; +1 rejected with 431.
  {
    const std::string line = "GET /1234 HTTP/1.1";  // 18 bytes
    auto ok = parse_raw(line + "\r\nHost: 127.0.0.1\r\n\r\n", 1024, 1024, 16, line.size());
    CHECK(ok.ok);
    auto fail = parse_raw(line + "\r\nHost: 127.0.0.1\r\n\r\n", 1024, 1024, 16, line.size() - 1);
    CHECK(!fail.ok);
    CHECK_EQ(fail.status, 431);
  }

  // Exact max_header_count accepted; +1 rejected with 431.
  {
    const std::string req2 = "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nH2: b\r\n\r\n";
    auto ok = parse_raw(req2, 1024, 1024, 2, 1024);
    CHECK(ok.ok);
    const std::string req3 = "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nH2: b\r\nH3: c\r\n\r\n";
    auto fail = parse_raw(req3, 1024, 1024, 2, 1024);
    CHECK(!fail.ok);
    CHECK_EQ(fail.status, 431);
  }

  // Exact max_header_bytes accepted (including split across \r\n\r and \n); +1 rejected with 431.
  {
    const std::string head = "GET / HTTP/1.1\r\nHost: abcd";  // 26 bytes
    auto ok = parse_raw(head + "\r\n\r\n", 1024, head.size(), 16, 1024);
    CHECK(ok.ok);

    // Split right before final '\n' at exact max_header_bytes boundary.
    int fds[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    std::thread writer([wfd = fds[1], head]() {
      std::string p1 = head + "\r\n\r";
      server::send_all(wfd, p1.data(), p1.size());
      std::string p2 = "\n";
      server::send_all(wfd, p2.data(), p2.size());
      ::close(wfd);
    });
    std::string buf, err;
    server::HttpRequest rq;
    int status = -1;
    CHECK(server::read_request(fds[0], buf, rq, 1024, &err, &status, head.size(), 16, 1024));
    ::close(fds[0]);
    writer.join();

    // +1 byte with terminator -> 431.
    auto fail1 = parse_raw(head + "e\r\n\r\n", 1024, head.size(), 16, 1024);
    CHECK(!fail1.ok);
    CHECK_EQ(fail1.status, 431);

    // Oversized headers without terminator -> 431.
    auto fail2 = parse_raw(std::string(head.size() + 16, 'A'), 1024, head.size(), 16, 1024);
    CHECK(!fail2.ok);
    CHECK_EQ(fail2.status, 431);
  }
}

namespace {
class DummyBackend : public server::Backend {
 public:
  std::string model_id() const override { return "dummy"; }
  server::Finish generate(const std::vector<int32_t>&, const server::GenParams&,
                          const std::function<bool(int32_t)>&) override {
    return server::Finish::Stop;
  }
};
}  // namespace

static std::string send_raw_and_read_resp(int port, const std::string& raw) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return "";
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (::connect(fd, (sockaddr*)&a, sizeof a) != 0) {
    ::close(fd);
    return "";
  }
  if (!raw.empty()) server::send_all(fd, raw.data(), raw.size());
  ::shutdown(fd, SHUT_WR);
  std::string out;
  char tmp[4096];
  ssize_t k;
  while ((k = ::recv(fd, tmp, sizeof tmp, 0)) > 0) out.append(tmp, (size_t)k);
  ::close(fd);
  return out;
}

static void test_server_status_mapping() {
  tok::Tokenizer tk;
  DummyBackend be;
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.max_body_bytes = 32;
  cfg.max_header_bytes = 128;
  cfg.max_header_count = 4;
  cfg.max_request_line_bytes = 64;

  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  const int port = srv.port();
  CHECK(port > 0);

  // Valid request -> 200 OK
  {
    std::string resp = send_raw_and_read_resp(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    CHECK(resp.find("HTTP/1.1 200 OK\r\n") == 0);
  }

  // Negative Content-Length -> 400 Bad Request (not 413!)
  {
    std::string resp = send_raw_and_read_resp(port, "POST /health HTTP/1.1\r\nContent-Length: -1\r\n\r\n");
    CHECK(resp.find("HTTP/1.1 400 Bad Request\r\n") == 0);
  }

  // Oversized body -> 413 Payload Too Large
  {
    std::string resp =
        send_raw_and_read_resp(port, "POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 64\r\n\r\n");
    CHECK(resp.find("HTTP/1.1 413 Payload Too Large\r\n") == 0);
  }

  // Header cap exceeded -> 431 Request Header Fields Too Large
  {
    std::string resp = send_raw_and_read_resp(
        port, "GET /health HTTP/1.1\r\nH1: a\r\nH2: b\r\nH3: c\r\nH4: d\r\nH5: e\r\n\r\n");
    CHECK(resp.find("HTTP/1.1 431 Request Header Fields Too Large\r\n") == 0);
  }

  // Unsupported Transfer-Encoding -> 501 Not Implemented; chunked body on GET /health -> 413
  {
    std::string resp = send_raw_and_read_resp(
        port, "POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: gzip\r\n\r\n");
    CHECK(resp.find("HTTP/1.1 501 Not Implemented\r\n") == 0);

    std::string resp2 = send_raw_and_read_resp(
        port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
    CHECK(resp2.find("HTTP/1.1 413 Payload Too Large\r\n") == 0);
  }

  // Idle connection EOF -> silent close (empty response)
  {
    std::string resp = send_raw_and_read_resp(port, "");
    CHECK(resp.empty());
  }

  srv.stop();
}

static void test_read_headers_and_body_buffer_reclaim() {
  // 1. Split read_headers + read_body preserves pipelined requests and clean idle EOF.
  {
    int fds[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    const std::string wire =
        "POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: 3\r\n\r\nabc"
        "GET /b HTTP/1.1\r\nHost: x\r\n\r\n";
    server::send_all(fds[1], wire.data(), wire.size());
    ::close(fds[1]);

    std::string buf, err;
    server::HttpRequest rq;
    size_t clen = 0;
    int status = -1;

    CHECK(server::read_headers(fds[0], buf, rq, clen, &err, &status));
    CHECK_EQ(clen, (size_t)3);
    CHECK_EQ(rq.method, std::string("POST"));
    CHECK_EQ(rq.path, std::string("/a"));
    CHECK(server::read_body(fds[0], buf, rq, clen, 1024, &err, &status));
    CHECK_EQ(rq.body, std::string("abc"));

    CHECK(server::read_headers(fds[0], buf, rq, clen, &err, &status));
    CHECK_EQ(clen, (size_t)0);
    CHECK_EQ(rq.method, std::string("GET"));
    CHECK_EQ(rq.path, std::string("/b"));
    CHECK(server::read_body(fds[0], buf, rq, clen, 1024, &err, &status));
    CHECK(rq.body.empty());

    CHECK(!server::read_headers(fds[0], buf, rq, clen, &err, &status));
    CHECK_EQ(status, 0);
    CHECK(err.empty());
    ::close(fds[0]);
  }

  // 2. When buf holds the exact body with no pipelined bytes, read_body moves buf without copying
  //    and resets buf.capacity() <= kMaxRetainedBuf.
  {
    const size_t body_len = 128u << 10;  // 128 KiB (> kMaxRetainedBuf)
    std::string buf(body_len, 'M');
    const char* prev_ptr = buf.data();
    CHECK(buf.capacity() > server::kMaxRetainedBuf);

    server::HttpRequest rq;
    std::string err;
    int status = -1;
    CHECK(server::read_body(-1, buf, rq, body_len, body_len * 2, &err, &status));
    CHECK_EQ(rq.body.size(), body_len);
    CHECK_EQ(rq.body.data(), prev_ptr);  // zero-copy move
    CHECK(buf.empty());
    CHECK(buf.capacity() <= server::kMaxRetainedBuf);
  }

  // 3. Socket-streamed >64 KiB body with no pipelined bytes drops buf.capacity() <= kMaxRetainedBuf.
  {
    const size_t body_len = 128u << 10;
    const std::string payload(body_len, 'Z');
    const std::string wire =
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: " +
        std::to_string(body_len) + "\r\n\r\n" + payload;
    int fds[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    std::thread writer([wfd = fds[1], wire]() {
      server::send_all(wfd, wire.data(), wire.size());
      ::close(wfd);
    });
    std::string buf, err;
    server::HttpRequest rq;
    size_t clen = 0;
    int status = -1;
    CHECK(server::read_headers(fds[0], buf, rq, clen, &err, &status));
    CHECK_EQ(clen, body_len);
    CHECK(server::read_body(fds[0], buf, rq, clen, body_len * 2, &err, &status));
    CHECK_EQ(rq.body, payload);
    CHECK(buf.empty());
    CHECK(buf.capacity() <= server::kMaxRetainedBuf);
    ::close(fds[0]);
    writer.join();
  }

  // 4. Socket-streamed >64 KiB body followed by pipelined bytes preserves the pipelined request
  //    and compacts buf.capacity() <= kMaxRetainedBuf.
  {
    const size_t body_len = 128u << 10;
    const std::string payload(body_len, 'P');
    const std::string next_req = "GET /next HTTP/1.1\r\nHost: x\r\n\r\n";
    const std::string wire =
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: " +
        std::to_string(body_len) + "\r\n\r\n" + payload + next_req;
    int fds[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    std::thread writer([wfd = fds[1], wire]() {
      server::send_all(wfd, wire.data(), wire.size());
      ::close(wfd);
    });
    std::string buf, err;
    server::HttpRequest rq;
    size_t clen = 0;
    int status = -1;
    CHECK(server::read_headers(fds[0], buf, rq, clen, &err, &status));
    CHECK_EQ(clen, body_len);
    CHECK(server::read_body(fds[0], buf, rq, clen, body_len * 2, &err, &status));
    CHECK_EQ(rq.body, payload);
    CHECK(buf.capacity() <= server::kMaxRetainedBuf);

    // Second pipelined request must parse cleanly from the compacted buffer.
    CHECK(server::read_headers(fds[0], buf, rq, clen, &err, &status));
    CHECK_EQ(clen, (size_t)0);
    CHECK_EQ(rq.method, std::string("GET"));
    CHECK_EQ(rq.path, std::string("/next"));
    CHECK(server::read_body(fds[0], buf, rq, clen, body_len * 2, &err, &status));
    CHECK(rq.body.empty());
    CHECK(buf.empty());
    CHECK(buf.capacity() <= server::kMaxRetainedBuf);
    ::close(fds[0]);
    writer.join();
  }
}

static void test_chunked_request_bodies() {
  // 1. Multi-chunk, mixed-case hex, chunk extensions, multi-zero terminator, and valid trailers.
  {
    const std::string wire =
        "POST /v1/completions HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Transfer-Encoding: Chunked\r\n\r\n"
        "5;ext=1\r\nHello\r\n"
        "a ;foo=\"bar\"\r\n, chunked \r\n"
        "6\r\nworld!\r\n"
        "000;last=yes\r\n"
        "X-Checksum: deadbeef\r\n"
        "X-Trace: 123\r\n"
        "\r\n";
    auto r = parse_raw(wire);
    CHECK(r.ok);
    CHECK(r.rq.chunked);
    CHECK_EQ(r.rq.body, std::string("Hello, chunked world!"));
    CHECK(r.remaining_buf.empty());
  }

  // 2. Pipelined chunked request followed immediately by GET on the same connection.
  {
    int fds[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    const std::string wire =
        "POST /a HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
        "3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n"
        "GET /b HTTP/1.1\r\nHost: x\r\n\r\n";
    server::send_all(fds[1], wire.data(), wire.size());
    ::close(fds[1]);

    std::string buf, err;
    server::HttpRequest rq;
    int status = -1;
    CHECK(server::read_request(fds[0], buf, rq, 1024, &err, &status));
    CHECK(rq.chunked);
    CHECK_EQ(rq.method, std::string("POST"));
    CHECK_EQ(rq.path, std::string("/a"));
    CHECK_EQ(rq.body, std::string("abcde"));

    CHECK(server::read_request(fds[0], buf, rq, 1024, &err, &status));
    CHECK(!rq.chunked);
    CHECK_EQ(rq.method, std::string("GET"));
    CHECK_EQ(rq.path, std::string("/b"));
    CHECK(rq.body.empty());
    ::close(fds[0]);
  }

  // 3. Invalid chunk size lines -> 400.
  const char* bad_sizes[] = {"", "xyz", "-5", "+5", "0x5", " 5", "5 junk"};
  for (const char* sz : bad_sizes) {
    std::string wire = std::string("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n") +
                       sz + "\r\nhello\r\n0\r\n\r\n";
    auto r = parse_raw(wire);
    CHECK(!r.ok);
    CHECK_EQ(r.status, 400);
  }

  // 4. Malformed chunk terminator (missing CRLF after chunk payload) -> 400.
  {
    auto r = parse_raw("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
                       "5\r\nhelloXX0\r\n\r\n");
    CHECK(!r.ok);
    CHECK_EQ(r.status, 400);
  }

  // 5. Truncated chunked streams -> 400.
  {
    auto r1 = parse_raw("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhel");
    CHECK(!r1.ok);
    CHECK_EQ(r1.status, 400);

    auto r2 = parse_raw("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n");
    CHECK(!r2.ok);
    CHECK_EQ(r2.status, 400);
  }

  // 6. Oversized chunked bodies (single chunk, cumulative multi-chunk, and hex overflow) -> 413.
  {
    auto r1 = parse_raw("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
                        "20\r\n" + std::string(32, 'a') + "\r\n0\r\n\r\n", /*max_body=*/16);
    CHECK(!r1.ok);
    CHECK_EQ(r1.status, 413);

    auto r2 = parse_raw("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
                        "a\r\n0123456789\r\na\r\n0123456789\r\n0\r\n\r\n", /*max_body=*/16);
    CHECK(!r2.ok);
    CHECK_EQ(r2.status, 413);

    auto r3 = parse_raw("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
                        "fffffffffffffffff\r\n", /*max_body=*/1024);
    CHECK(!r3.ok);
    CHECK_EQ(r3.status, 413);
  }

  // 7. Oversized chunk header line -> 400.
  {
    std::string wire = "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n5;" +
                       std::string(9000, 'a') + "\r\nhello\r\n0\r\n\r\n";
    auto r = parse_raw(wire);
    CHECK(!r.ok);
    CHECK_EQ(r.status, 400);
  }

  // 8. Malformed trailer -> 400; too many trailers / oversized trailer -> 431.
  {
    auto r1 = parse_raw("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
                        "0\r\nBadTrailerLine\r\n\r\n");
    CHECK(!r1.ok);
    CHECK_EQ(r1.status, 400);

    std::string many = "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n";
    for (int i = 0; i < 130; i++) many += "X-T: v\r\n";
    many += "\r\n";
    auto r2 = parse_raw(many);
    CHECK(!r2.ok);
    CHECK_EQ(r2.status, 431);

    std::string big_tr = "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX-Big: " +
                         std::string(70000, 'z') + "\r\n\r\n";
    auto r3 = parse_raw(big_tr);
    CHECK(!r3.ok);
    CHECK_EQ(r3.status, 431);
  }

  // 9. Valid RFC 9112 §7.1.1 chunk extensions (name-only, multiple, BWS around ';'/'=', token and quoted-string) -> 200.
  {
    const std::string wire =
        "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
        "2;flag\r\nhi\r\n"
        "3 ; a = tok ; b = \"quoted \\\"val\\\\\\t !#~\"\r\n123\r\n"
        "1;empty=\"\"\t;flag2\r\n!\r\n"
        "0 ; fin=1\r\n\r\n";
    auto r = parse_raw(wire);
    CHECK(r.ok);
    CHECK_EQ(r.rq.body, std::string("hi123!"));
  }

  // 10. Bare trailing whitespace and malformed chunk extensions -> 400.
  {
    const char* bad_ext_lines[] = {
        "5 ",
        "5\t",
        "5;flag ",
        "5;flag\t",
        "5;ext=1 ",
        "5;ext=\"ok\" ",
        "5;",
        "5;=val",
        "5;ext=",
        "5;ext=\"unterminated",
        "5;ext=\"a\"junk",
        "5;ext=\"a\"\"b\"",
        "5;ext=\"\\\"",
        "5;ext=v1 v2",
        "5;bad name=1",
    };
    for (const char* line : bad_ext_lines) {
      std::string wire = std::string("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n") +
                         line + "\r\nhello\r\n0\r\n\r\n";
      auto r = parse_raw(wire);
      CHECK(!r.ok);
      CHECK_EQ(r.status, 400);
      CHECK_EQ(r.err_kind, server::ReadError::BadRequest);
    }
  }

  // 11. ASCII control bytes in chunk extensions (token, quoted-string qdtext, quoted-pair) -> 400.
  {
    const unsigned char ctrl_bytes[] = {0x01, 0x08, 0x0B, 0x1F, 0x7F};
    for (unsigned char cb : ctrl_bytes) {
      const char ch = static_cast<char>(cb);
      std::vector<std::string> bad_lines;
      bad_lines.push_back(std::string("5;ext") + ch + "=1");
      bad_lines.push_back(std::string("5;ext=v") + ch);
      bad_lines.push_back(std::string("5;ext=\"v") + ch + "\"");
      bad_lines.push_back(std::string("5;ext=\"\\") + ch + "\"");
      for (const auto& line : bad_lines) {
        std::string wire = "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n" +
                           line + "\r\nhello\r\n0\r\n\r\n";
        auto r = parse_raw(wire);
        CHECK(!r.ok);
        CHECK_EQ(r.status, 400);
        CHECK_EQ(r.err_kind, server::ReadError::BadRequest);
      }
    }
  }

  // 12. Cumulative chunk extension overhead exceeding kMaxChunkOverheadBytes -> 413.
  {
    // Each chunk: "1;e=" + 7990 'a's + "\r\n" + "x\r\n" => 7996 + 2 = 7998 overhead bytes, 1 body byte.
    // ~132 chunks exceed kMaxChunkOverheadBytes (1 MiB) while body is only ~132 bytes.
    const std::string ext_line = "1;e=" + std::string(7990, 'a') + "\r\nx\r\n";
    const size_t overhead_per_chunk = (4 + 7990 + 2) + 2;
    const size_t num_chunks = (server::kMaxChunkOverheadBytes / overhead_per_chunk) + 2;
    std::string wire = "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n";
    wire.reserve(wire.size() + num_chunks * ext_line.size() + 5);
    for (size_t i = 0; i < num_chunks; i++) wire += ext_line;
    wire += "0\r\n\r\n";
    auto r = parse_raw(wire);
    CHECK(!r.ok);
    CHECK_EQ(r.status, 413);
    CHECK_EQ(r.err_kind, server::ReadError::TooLarge);
  }

  // 13. Terminating 0-chunk line pushing cumulative overhead over kMaxChunkOverheadBytes -> 413.
  {
    // Fill overhead to just under kMaxChunkOverheadBytes, then overflow on the final "0;e=..." line.
    const std::string ext_line = "1;e=" + std::string(7990, 'a') + "\r\nx\r\n";
    const size_t overhead_per_chunk = (4 + 7990 + 2) + 2;
    const size_t fit_chunks = server::kMaxChunkOverheadBytes / overhead_per_chunk;
    const size_t rem = server::kMaxChunkOverheadBytes - fit_chunks * overhead_per_chunk;
    std::string wire = "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n";
    for (size_t i = 0; i < fit_chunks; i++) wire += ext_line;
    // Terminating line overhead = 4 + rem + 2 > rem, pushing total strictly over kMaxChunkOverheadBytes.
    wire += "0;e=" + std::string(rem, 'b') + "\r\n\r\n";
    auto r = parse_raw(wire);
    CHECK(!r.ok);
    CHECK_EQ(r.status, 413);
    CHECK_EQ(r.err_kind, server::ReadError::TooLarge);
  }

  // 14. Excessive chunk count (> kMaxChunkCount) with small overhead -> 413.
  {
    std::string wire = "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n";
    const std::string one_chunk = "1\r\na\r\n";
    wire.reserve(wire.size() + (server::kMaxChunkCount + 1) * one_chunk.size() + 5);
    for (size_t i = 0; i <= server::kMaxChunkCount; i++) wire += one_chunk;
    wire += "0\r\n\r\n";
    auto r = parse_raw(wire);
    CHECK(!r.ok);
    CHECK_EQ(r.status, 413);
    CHECK_EQ(r.err_kind, server::ReadError::TooLarge);
  }
}

static void test_duplicate_headers_and_connection_preservation() {
  // Duplicate Origin headers (same case, mixed case, identical values) -> 400.
  {
    auto r1 = parse_raw("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Origin: http://a.example\r\nOrigin: http://b.example\r\n\r\n");
    CHECK(!r1.ok);
    CHECK_EQ(r1.status, 400);

    auto r2 = parse_raw("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Origin: http://127.0.0.1\r\norigin: http://127.0.0.1\r\n\r\n");
    CHECK(!r2.ok);
    CHECK_EQ(r2.status, 400);
  }

  // Duplicate Authorization headers (same case, mixed case) -> 400.
  {
    auto r1 = parse_raw("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Authorization: Bearer a\r\nAuthorization: Bearer b\r\n\r\n");
    CHECK(!r1.ok);
    CHECK_EQ(r1.status, 400);

    auto r2 = parse_raw("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Authorization: Bearer a\r\nauthorization: Bearer a\r\n\r\n");
    CHECK(!r2.ok);
    CHECK_EQ(r2.status, 400);
  }

  // Single Origin and Authorization headers remain valid.
  {
    auto r = parse_raw("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                       "Origin: http://127.0.0.1\r\nAuthorization: Bearer tok\r\n\r\n");
    CHECK(r.ok);
    CHECK_EQ(r.rq.header("origin"), std::string("http://127.0.0.1"));
    CHECK_EQ(r.rq.header("authorization"), std::string("Bearer tok"));
  }

  // Multi-line Connection headers are preserved as comma-separated values instead of overwritten.
  {
    auto r1 = parse_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Connection: keep-alive\r\nConnection: close\r\n\r\n");
    CHECK(r1.ok);
    CHECK_EQ(r1.rq.header("connection"), std::string("keep-alive, close"));

    auto r2 = parse_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Connection: upgrade\r\nconnection: Keep-Alive\r\nConnection: close\r\n\r\n");
    CHECK(r2.ok);
    CHECK_EQ(r2.rq.header("connection"), std::string("upgrade, Keep-Alive, close"));

    auto r3 = parse_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Connection:\r\nConnection: close\r\n\r\n");
    CHECK(r3.ok);
    CHECK_EQ(r3.rq.header("connection"), std::string("close"));

    auto r4 = parse_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Connection: keep-alive\r\nConnection: \r\n\r\n");
    CHECK(r4.ok);
    CHECK_EQ(r4.rq.header("connection"), std::string("keep-alive"));
  }
}

int main() {
  test_valid_requests();
  test_keepalive_pipelining_and_eof();
  test_framing_smuggling_and_te();
  test_content_length_validation();
  test_request_line_validation();
  test_header_validation();
  test_header_caps();
  test_server_status_mapping();
  test_read_headers_and_body_buffer_reclaim();
  test_chunked_request_bodies();
  test_duplicate_headers_and_connection_preservation();
  fprintf(stderr, "test_http_parser: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
