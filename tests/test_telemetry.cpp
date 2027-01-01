// Unit and HTTP integration tests for Engram, quantization profile, dense weights, and memory telemetry.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "gguf/gguf.hpp"
#include "model/telemetry.hpp"
#include "server/http.hpp"
#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (cond) {                                                                  \
      g_pass++;                                                                  \
    } else {                                                                     \
      g_fail++;                                                                  \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
    }                                                                            \
  } while (0)

namespace {

struct TensorSpec {
  std::string name;
  GType type;
};

struct TempFile {
  std::string path;
  explicit TempFile(std::string p) : path(std::move(p)) {}
  ~TempFile() { if (!path.empty()) unlink(path.c_str()); }
};

void write_synth_gguf(const std::string& path, const std::vector<TensorSpec>& specs) {
  std::vector<uint8_t> buf;
  auto put_raw = [&](const void* p, size_t n) {
    const auto* b = (const uint8_t*)p;
    buf.insert(buf.end(), b, b + n);
  };
  auto put_u32 = [&](uint32_t v) { put_raw(&v, 4); };
  auto put_u64 = [&](uint64_t v) { put_raw(&v, 8); };

  put_raw("GGUF", 4);
  put_u32(3);
  put_u64((uint64_t)specs.size());
  put_u64(0);
  for (const auto& s : specs) {
    put_u64((uint64_t)s.name.size());
    put_raw(s.name.data(), s.name.size());
    put_u32(1);
    put_u64(256);
    put_u32((uint32_t)s.type);
    put_u64(0);
  }
  while (buf.size() % 32 != 0) buf.push_back(0);
  buf.resize(buf.size() + 2048, 0);

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  CHECK(out.good());
  out.write((const char*)buf.data(), (std::streamsize)buf.size());
  CHECK(out.good());
}

void test_quant_profile_extraction() {
  const std::string pid = std::to_string((long)getpid());
  TempFile model_file("/tmp/macseek_test_telemetry_model_" + pid + ".gguf");
  TempFile engram_file("/tmp/macseek_test_telemetry_engram_" + pid + ".gguf");

  // Mixed quantization across 3 layers + embedded Engram.
  std::vector<TensorSpec> specs = {
      {"token_embd.weight", GType::Q6_K},
      {"per_layer_token_embd.weight", GType::IQ4_NL},
      {"blk.0.ffn_gate_exps.weight", GType::IQ1_S},
      {"blk.0.ffn_down_exps.weight", GType::IQ1_S},
      {"blk.0.ffn_gate_shexp.weight", GType::Q6_K},
      {"blk.1.ffn_gate_exps.weight", GType::IQ2_XXS},
      {"blk.1.ffn_down_exps.weight", GType::IQ2_XXS},
      {"blk.1.ffn_gate_shexp.weight", GType::Q8_0},
      {"blk.2.ffn_gate_exps.weight", GType::IQ1_S},
      {"blk.2.ffn_down_exps.weight", GType::IQ2_S},
      {"blk.2.ffn_gate_shexp.weight", GType::Q6_K},
  };
  write_synth_gguf(model_file.path, specs);
  {
    Gguf g(std::vector<std::string>{model_file.path});
    ds41::QuantProfile qp = ds41::extract_quant_profile(g, 3, nullptr);
    CHECK(qp.token_embd == "Q6_K");
    CHECK(qp.engram == "IQ4_NL");
    CHECK(qp.routed_gate_up.size() == 2);
    CHECK(qp.routed_gate_up[0] == "IQ1_S");
    CHECK(qp.routed_gate_up[1] == "IQ2_XXS");
    CHECK(qp.routed_down.size() == 3);
    CHECK(qp.routed_down[0] == "IQ1_S");
    CHECK(qp.routed_down[1] == "IQ2_XXS");
    CHECK(qp.routed_down[2] == "IQ2_S");
    CHECK(qp.shared.size() == 2);
    CHECK(qp.shared[0] == "Q6_K");
    CHECK(qp.shared[1] == "Q8_0");
  }

  // External Engram GGUF fallback when per_layer_token_embd.weight is absent from model GGUF.
  specs.erase(specs.begin() + 1);  // remove per_layer_token_embd.weight
  write_synth_gguf(model_file.path, specs);
  write_synth_gguf(engram_file.path, {{"per_layer_token_embd.weight", GType::Q3_K}});
  {
    Gguf g(std::vector<std::string>{model_file.path});
    Gguf eg(std::vector<std::string>{engram_file.path});
    ds41::QuantProfile qp = ds41::extract_quant_profile(g, 3, &eg);
    CHECK(qp.engram == "Q3_K");
    CHECK(qp.token_embd == "Q6_K");
  }
}

void test_props_and_stats_serialization() {
  ds41::QuantProfile qp;
  qp.routed_gate_up = {"Q4_K"};
  qp.routed_down = {"Q4_K", "Q6_K"};
  qp.shared = {"Q8_0"};
  qp.token_embd = "Q6_K";
  qp.engram = "IQ4_NL";

  ds41::EngramPropsInfo einfo;
  einfo.external = true;
  einfo.filename = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf";
  einfo.type = "IQ4_NL";
  einfo.cache_bytes = 512ull << 20;
  einfo.mode = "exact";
  einfo.threads = 32;
  einfo.nocache = true;
  einfo.row_bytes = 144;
  einfo.n_rows = 768022850ull;

  ds41::DenseWeightsInfo dinfo;
  dinfo.bytes = 6700148981ull;
  dinfo.arena_bytes = 6710886400ull;
  dinfo.locked = true;
  dinfo.token_embd_resident = false;

  json::Value props = ds41::build_props_telemetry(qp, &einfo, &dinfo);
  json::Value parsed = json::parse_or_null(props.dump());
  CHECK(parsed.is_object());
  CHECK(parsed["quant_profile"]["routed_gate_up"][0].str() == "Q4_K");
  CHECK(parsed["quant_profile"]["routed_down"].size() == 2);
  CHECK(parsed["quant_profile"]["routed_down"][1].str() == "Q6_K");
  CHECK(parsed["quant_profile"]["shared"][0].str() == "Q8_0");
  CHECK(parsed["quant_profile"]["token_embd"].str() == "Q6_K");
  CHECK(parsed["quant_profile"]["engram"].str() == "IQ4_NL");

  CHECK(parsed["engram"]["external"].as_bool() == true);
  CHECK(parsed["engram"]["filename"].str() == "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf");
  CHECK(parsed["engram"]["type"].str() == "IQ4_NL");
  CHECK(parsed["engram"]["cache_bytes"].as_int() == (long long)(512ull << 20));
  CHECK(parsed["engram"]["mode"].str() == "exact");
  CHECK(parsed["engram"]["threads"].as_int() == 32);
  CHECK(parsed["engram"]["nocache"].as_bool() == true);
  CHECK(parsed["engram"]["row_bytes"].as_int() == 144);
  CHECK(parsed["engram"]["n_rows"].as_int() == 768022850ll);

  CHECK(parsed["dense_weights"]["bytes"].as_int() == 6700148981ll);
  CHECK(parsed["dense_weights"]["arena_bytes"].as_int() == 6710886400ll);
  CHECK(parsed["dense_weights"]["locked"].as_bool() == true);
  CHECK(parsed["dense_weights"]["token_embd_resident"].as_bool() == false);

  // Null optional pointers omit engram / dense_weights cleanly.
  json::Value minimal = ds41::build_props_telemetry(qp, nullptr, nullptr);
  CHECK(minimal.has("quant_profile"));
  CHECK(!minimal.has("engram"));
  CHECK(!minimal.has("dense_weights"));

  // EngramStats serialization (active + zero edge case).
  EngramStats est;
  est.requests = 100;
  est.rows = 4800;
  est.unique = 4000;
  est.cache_hits = 3656;
  est.reads = 344;
  est.bytes_read = 49536;
  est.fetch_ms = 34.0;
  json::Value ej = json::parse_or_null(ds41::build_engram_stats_json(est).dump());
  CHECK(ej["requests"].as_int() == 100);
  CHECK(ej["rows"].as_int() == 4800);
  CHECK(ej["unique"].as_int() == 4000);
  CHECK(ej["cache_hits"].as_int() == 3656);
  CHECK(std::fabs(ej["hit_rate"].as_double() - 0.914) < 1e-6);
  CHECK(ej["reads"].as_int() == 344);
  CHECK(ej["bytes_read"].as_int() == 49536);
  CHECK(std::fabs(ej["fetch_ms"].as_double() - 34.0) < 1e-6);

  EngramStats empty_est;
  json::Value ej0 = ds41::build_engram_stats_json(empty_est);
  CHECK(ej0["hit_rate"].as_double() == 0.0);

  // MemStatus serialization: healthy, negative deltas, model pressure, swap growth, compressed growth.
  const uint64_t G = 1024ull << 20;
  MemStatus base;
  base.total = 64 * G;
  base.available = 16 * G;
  base.wired = 40 * G;
  base.compressed = 2 * G;
  base.swap_used = 100ull << 20;
  base.swap_total = 4 * G;
  base.self_rss = 44 * G;
  base.self_footprint = 45 * G;

  MemStatus healthy = base;
  healthy.compressed = base.compressed - (64ull << 20);
  json::Value mh = json::parse_or_null(ds41::build_memory_stats_json(healthy, base, false).dump());
  CHECK(mh["total"].as_int() == (long long)(64 * G));
  CHECK(mh["pressure"].as_bool() == false);
  CHECK(mh["pressure_reasons"].is_array());
  CHECK(mh["pressure_reasons"].size() == 0);
  CHECK(mh["swap_delta"].as_int() == 0);
  CHECK(mh["compressed_delta"].as_int() == -(long long)(64ull << 20));

  // Sub-threshold swap growth (4 MiB and exact 128 MiB boundary) must stay healthy with empty pressure_reasons.
  MemStatus swap_minor = base;
  swap_minor.swap_used = base.swap_used + (4ull << 20);
  json::Value ms_minor = json::parse_or_null(ds41::build_memory_stats_json(swap_minor, base, false).dump());
  CHECK(ms_minor["pressure"].as_bool() == false);
  CHECK(ms_minor["pressure_reasons"].is_array());
  CHECK(ms_minor["pressure_reasons"].size() == 0);
  CHECK(ms_minor["swap_delta"].as_int() == (long long)(4ull << 20));

  MemStatus swap_boundary = base;
  swap_boundary.swap_used = base.swap_used + (128ull << 20);
  json::Value ms_boundary = ds41::build_memory_stats_json(swap_boundary, base, false);
  CHECK(ms_boundary["pressure"].as_bool() == false);
  CHECK(ms_boundary["pressure_reasons"].size() == 0);

  json::Value mp_flag = json::parse_or_null(ds41::build_memory_stats_json(healthy, base, true).dump());
  CHECK(mp_flag["pressure"].as_bool() == true);
  CHECK(mp_flag["pressure_reasons"].size() == 1);
  CHECK(mp_flag["pressure_reasons"][0].str() == "model");

  MemStatus swap_up = base;
  swap_up.swap_used = base.swap_used + (256ull << 20);
  json::Value ms_up = json::parse_or_null(ds41::build_memory_stats_json(swap_up, base, false).dump());
  CHECK(ms_up["pressure"].as_bool() == true);
  CHECK(ms_up["pressure_reasons"].size() == 1);
  CHECK(ms_up["pressure_reasons"][0].str() == "swap");
  CHECK(ms_up["swap_delta"].as_int() == (long long)(256ull << 20));

  MemStatus comp_up = base;
  comp_up.swap_used = base.swap_used + (2ull << 20);  // sub-threshold swap noise must not appear in reasons
  comp_up.compressed = base.compressed + (1536ull << 20);
  json::Value mc_up = json::parse_or_null(ds41::build_memory_stats_json(comp_up, base, false).dump());
  CHECK(mc_up["pressure"].as_bool() == true);
  CHECK(mc_up["pressure_reasons"].size() == 1);
  CHECK(mc_up["pressure_reasons"][0].str() == "compressed");
  CHECK(mc_up["compressed_delta"].as_int() == (long long)(1536ull << 20));

  // Combined pressure states preserve deterministic order: swap, compressed, model.
  MemStatus both_up = base;
  both_up.swap_used = base.swap_used + (256ull << 20);
  both_up.compressed = base.compressed + (1536ull << 20);
  json::Value m_both = json::parse_or_null(ds41::build_memory_stats_json(both_up, base, false).dump());
  CHECK(m_both["pressure"].as_bool() == true);
  CHECK(m_both["pressure_reasons"].size() == 2);
  CHECK(m_both["pressure_reasons"][0].str() == "swap");
  CHECK(m_both["pressure_reasons"][1].str() == "compressed");

  json::Value m_all = json::parse_or_null(ds41::build_memory_stats_json(both_up, base, true).dump());
  CHECK(m_all["pressure"].as_bool() == true);
  CHECK(m_all["pressure_reasons"].size() == 3);
  CHECK(m_all["pressure_reasons"][0].str() == "swap");
  CHECK(m_all["pressure_reasons"][1].str() == "compressed");
  CHECK(m_all["pressure_reasons"][2].str() == "model");

  // VisionStats serialization: unloaded default vs loaded post-encode.
  ds41::VisionStats v0;
  json::Value vj0 = json::parse_or_null(ds41::build_vision_stats_json(v0).dump());
  CHECK(vj0["loaded"].as_bool() == false);
  CHECK(vj0["proj_dim"].as_int() == 0);
  CHECK(vj0["max_image_tokens"].as_int() == 0);
  CHECK(vj0["last_images"].as_int() == 0);
  CHECK(vj0["last_tokens"].as_int() == 0);
  CHECK(std::fabs(vj0["last_encode_ms"].as_double()) < 1e-9);
  CHECK(vj0["total_images"].as_int() == 0);
  CHECK(std::fabs(vj0["total_encode_ms"].as_double()) < 1e-9);

  ds41::VisionStats v1;
  v1.loaded = true;
  v1.proj_dim = 5120;
  v1.max_image_tokens = 1024;
  v1.last_images = 2;
  v1.last_tokens = 516;
  v1.last_encode_ms = 142.5;
  v1.total_images = 5;
  v1.total_encode_ms = 398.25;
  json::Value vj1 = json::parse_or_null(ds41::build_vision_stats_json(v1).dump());
  CHECK(vj1["loaded"].as_bool() == true);
  CHECK(vj1["proj_dim"].as_int() == 5120);
  CHECK(vj1["max_image_tokens"].as_int() == 1024);
  CHECK(vj1["last_images"].as_int() == 2);
  CHECK(vj1["last_tokens"].as_int() == 516);
  CHECK(std::fabs(vj1["last_encode_ms"].as_double() - 142.5) < 1e-6);
  CHECK(vj1["total_images"].as_int() == 5);
  CHECK(std::fabs(vj1["total_encode_ms"].as_double() - 398.25) < 1e-6);

  // Guarded decode throughput: 0/1 tokens, sub-ms wall time (< 1.0 ms), non-finite -> 0.0; >= 2 tokens & >= 1.0 ms -> rate.
  CHECK(ds41::compute_decode_tok_s(0, 10.0) == 0.0);
  CHECK(ds41::compute_decode_tok_s(1, 0.05) == 0.0);
  CHECK(ds41::compute_decode_tok_s(1, 50.0) == 0.0);
  CHECK(ds41::compute_decode_tok_s(2, 0.0) == 0.0);
  CHECK(ds41::compute_decode_tok_s(2, 0.05) == 0.0);
  CHECK(ds41::compute_decode_tok_s(2, 0.99) == 0.0);
  CHECK(ds41::compute_decode_tok_s(2, -1.0) == 0.0);
  CHECK(ds41::compute_decode_tok_s(2, std::nan("")) == 0.0);
  CHECK(ds41::compute_decode_tok_s(2, INFINITY) == 0.0);
  CHECK(std::fabs(ds41::compute_decode_tok_s(2, 1.0) - 2000.0) < 1e-6);
  CHECK(std::fabs(ds41::compute_decode_tok_s(2, 100.0) - 20.0) < 1e-6);
  CHECK(std::fabs(ds41::compute_decode_tok_s(50, 250.0) - 200.0) < 1e-6);
}

struct Resp {
  int status = 0;
  std::string body;
};

Resp http_get(int port, const std::string& path) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (connect(fd, (sockaddr*)&a, sizeof a) != 0) {
    close(fd);
    return {};
  }
  std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
  server::send_all(fd, req.data(), req.size());
  std::string raw;
  char buf[4096];
  ssize_t n;
  while ((n = read(fd, buf, sizeof buf)) > 0) raw.append(buf, (size_t)n);
  close(fd);

  Resp r;
  size_t hdr_end = raw.find("\r\n\r\n");
  if (hdr_end == std::string::npos) return r;
  size_t sp1 = raw.find(' ');
  if (sp1 != std::string::npos) r.status = atoi(raw.c_str() + sp1 + 1);
  r.body = raw.substr(hdr_end + 4);
  return r;
}

class TelemetryStubBackend : public server::Backend {
 public:
  std::string model_id() const override { return "deepseek-v4.1-flash-test"; }
  server::Finish generate(const std::vector<int32_t>&, const server::GenParams&,
                          const std::function<bool(int32_t)>&) override {
    return server::Finish::Stop;
  }
  int max_context() const override { return 200000; }

  server::BackendCapabilities capabilities() const override {
    server::BackendCapabilities c;
    c.vision_loaded = true;
    c.spec_k = 4;
    c.max_images_per_request = 4;
    c.max_image_edge = 2048;
    c.max_image_pixels = 4194304;
    c.max_request_pixels = 16777216;
    c.max_image_bytes = 20ull << 20;
    return c;
  }

  json::Value props_extra() const override {
    ds41::QuantProfile qp;
    qp.routed_gate_up = {"IQ1_S"};
    qp.routed_down = {"IQ1_S", "IQ2_XXS"};
    qp.shared = {"Q8_0", "Q6_K"};
    qp.token_embd = "Q6_K";
    qp.engram = "IQ4_NL";

    ds41::EngramPropsInfo einfo;
    einfo.external = true;
    einfo.filename = "engram.gguf";
    einfo.type = "IQ4_NL";
    einfo.cache_bytes = 512ull << 20;
    einfo.mode = "exact";
    einfo.threads = 32;
    einfo.nocache = true;
    einfo.row_bytes = 144;
    einfo.n_rows = 1000;

    ds41::DenseWeightsInfo dinfo;
    dinfo.bytes = 6ull << 30;
    dinfo.arena_bytes = 6ull << 30;
    dinfo.locked = true;
    dinfo.token_embd_resident = false;

    json::Value extra = ds41::build_props_telemetry(qp, &einfo, &dinfo);
    // Attempt to overwrite core / BackendCapabilities keys; Server must preserve its own fields.
    extra.set("model", json::Value("should-not-overwrite"));
    extra.set("vision_loaded", json::Value(false));
    extra.set("speculation", json::Value("bad"));
    return extra;
  }

  std::string status_json() const override {
    json::Value r = json::Value::object();
    r.set("model", json::Value(model_id()));
    r.set("phase", json::Value("decode"));
    r.set("context_used", json::Value(1024));
    r.set("context_max", json::Value(200000));
    r.set("requests", json::Value(3));
    EngramStats es;
    es.requests = 10;
    es.rows = 480;
    es.unique = 400;
    es.cache_hits = 360;
    es.reads = 40;
    es.bytes_read = 5760;
    es.fetch_ms = 3.2;
    r.set("engram", ds41::build_engram_stats_json(es));
    MemStatus base, cur;
    base.total = cur.total = 64ull << 30;
    base.available = cur.available = 12ull << 30;
    base.wired = cur.wired = 41ull << 30;
    base.compressed = cur.compressed = 3ull << 30;
    base.swap_used = 0;
    cur.swap_used = 256ull << 20;
    base.swap_total = cur.swap_total = 4ull << 30;
    base.self_footprint = cur.self_footprint = 45ull << 30;
    r.set("memory", ds41::build_memory_stats_json(cur, base, false));
    ds41::VisionStats vs;
    vs.loaded = true;
    vs.proj_dim = 5120;
    vs.max_image_tokens = 1024;
    vs.last_images = 1;
    vs.last_tokens = 258;
    vs.last_encode_ms = 84.5;
    vs.total_images = 3;
    vs.total_encode_ms = 240.0;
    r.set("vision", ds41::build_vision_stats_json(vs));
    return r.dump();
  }
};

tok::VocabData make_minimal_vocab() {
  tok::VocabData v;
  v.model = "gpt2";
  v.pre = "joyai-llm";
  v.tokens = {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"};
  v.types = {3, 3};
  // Standard GPT-2 byte-level unicode mapping for all 256 bytes.
  auto put_utf8 = [](uint32_t cp) {
    std::string s;
    if (cp < 0x80) s.push_back((char)cp);
    else { s.push_back((char)(0xC0 | (cp >> 6))); s.push_back((char)(0x80 | (cp & 0x3F))); }
    return s;
  };
  int extra = 0;
  for (int b = 0; b < 256; b++) {
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + extra++);
    v.tokens.push_back(put_utf8(cp));
    v.types.push_back(1);
  }
  v.bos = 0;
  v.eos = 1;
  return v;
}

void test_http_endpoints() {
  tok::Tokenizer tk;
  std::string tok_err;
  CHECK(tk.init(make_minimal_vocab(), &tok_err));

  // 1. Telemetry-enabled backend: /props, /v1/props, /v1/stats, /stats.
  {
    TelemetryStubBackend be;
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.model_name = "deepseek-v4.1-flash-test";
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    const int port = srv.port();
    CHECK(port > 0);

    for (const char* path : {"/props", "/v1/props"}) {
      Resp rp = http_get(port, path);
      CHECK(rp.status == 200);
      json::Value j = json::parse_or_null(rp.body);
      CHECK(j["model"].str() == "deepseek-v4.1-flash-test");
      CHECK(j["n_ctx"].as_int() == 200000);
      CHECK(j["supported_params"].is_array());
      CHECK(j["modalities"]["vision"].as_bool() == true);
      CHECK(j["vision_loaded"].as_bool() == true);
      CHECK(j["vision_limits"]["max_images_per_request"].as_int() == 4);
      CHECK(j["speculation"]["enabled"].as_bool() == true);
      CHECK(j["speculation"]["spec_k"].as_int() == 4);
      CHECK(j["quant_profile"]["routed_gate_up"][0].str() == "IQ1_S");
      CHECK(j["quant_profile"]["routed_down"].size() == 2);
      CHECK(j["quant_profile"]["engram"].str() == "IQ4_NL");
      CHECK(j["engram"]["external"].as_bool() == true);
      CHECK(j["engram"]["mode"].str() == "exact");
      CHECK(j["engram"]["threads"].as_int() == 32);
      CHECK(j["engram"]["nocache"].as_bool() == true);
      CHECK(j["dense_weights"]["locked"].as_bool() == true);
      CHECK(j["dense_weights"]["token_embd_resident"].as_bool() == false);
    }

    for (const char* path : {"/v1/stats", "/stats"}) {
      Resp rs = http_get(port, path);
      CHECK(rs.status == 200);
      json::Value j = json::parse_or_null(rs.body);
      CHECK(j["phase"].str() == "decode");
      CHECK(std::fabs(j["engram"]["hit_rate"].as_double() - 0.9) < 1e-6);
      CHECK(j["engram"]["reads"].as_int() == 40);
      CHECK(j["memory"]["pressure"].as_bool() == true);
      CHECK(j["memory"]["swap_used"].as_int() == (long long)(256ull << 20));
      CHECK(j["vision"]["loaded"].as_bool() == true);
      CHECK(j["vision"]["proj_dim"].as_int() == 5120);
      CHECK(j["vision"]["max_image_tokens"].as_int() == 1024);
      CHECK(j["vision"]["last_images"].as_int() == 1);
      CHECK(j["vision"]["last_tokens"].as_int() == 258);
      CHECK(std::fabs(j["vision"]["last_encode_ms"].as_double() - 84.5) < 1e-6);
      CHECK(j["vision"]["total_images"].as_int() == 3);
      CHECK(std::fabs(j["vision"]["total_encode_ms"].as_double() - 240.0) < 1e-6);
    }
    srv.stop();
  }

  // 2. EchoBackend: valid /props (no extra telemetry keys) and valid /v1/stats ("{}").
  {
    server::EchoBackend echo(tk, "macseek-echo");
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.model_name = "macseek-echo";
    server::Server srv(tk, echo, cfg);
    std::string err;
    CHECK(srv.start(&err));
    const int port = srv.port();
    CHECK(port > 0);

    Resp rp = http_get(port, "/props");
    CHECK(rp.status == 200);
    json::Value jp = json::parse_or_null(rp.body);
    CHECK(jp["model"].str() == "macseek-echo");
    CHECK(!jp.has("quant_profile"));
    CHECK(!jp.has("engram"));
    CHECK(!jp.has("dense_weights"));

    Resp rs = http_get(port, "/v1/stats");
    CHECK(rs.status == 200);
    json::Value js = json::parse_or_null(rs.body);
    CHECK(js.is_object());
    CHECK(!js.has("engram"));
    CHECK(!js.has("memory"));

    srv.stop();
  }
}

}  // namespace

int main() {
  test_quant_profile_extraction();
  test_props_and_stats_serialization();
  test_http_endpoints();
  fprintf(stderr, "test_telemetry: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
