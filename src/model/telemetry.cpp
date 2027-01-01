#include "model/telemetry.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "gguf/gguf.hpp"

namespace ms::ds41 {

namespace {

void add_unique(std::vector<std::string>& out, const std::string& val) {
  if (val.empty()) return;
  if (std::find(out.begin(), out.end(), val) == out.end()) out.push_back(val);
}

json::Value str_array(const std::vector<std::string>& items) {
  json::Value a = json::Value::array();
  for (const auto& s : items) a.push_back(json::Value(s));
  return a;
}

}  // namespace

QuantProfile extract_quant_profile(const Gguf& g, int n_layers, const Gguf* engram_g) {
  QuantProfile qp;
  if (const TensorInfo* te = g.find("token_embd.weight")) {
    qp.token_embd = type_name(te->type);
  }
  const TensorInfo* eng = g.find("per_layer_token_embd.weight");
  if (!eng && engram_g) eng = engram_g->find("per_layer_token_embd.weight");
  if (eng) {
    qp.engram = type_name(eng->type);
  }
  for (int l = 0; l < n_layers; l++) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    if (const TensorInfo* rg = g.find(pfx + "ffn_gate_exps.weight")) {
      add_unique(qp.routed_gate_up, type_name(rg->type));
    }
    if (const TensorInfo* rd = g.find(pfx + "ffn_down_exps.weight")) {
      add_unique(qp.routed_down, type_name(rd->type));
    }
    if (const TensorInfo* sh = g.find(pfx + "ffn_gate_shexp.weight")) {
      add_unique(qp.shared, type_name(sh->type));
    }
  }
  return qp;
}

json::Value build_props_telemetry(const QuantProfile& qp, const EngramPropsInfo* engram,
                                  const DenseWeightsInfo* dense) {
  json::Value root = json::Value::object();

  json::Value qv = json::Value::object();
  qv.set("routed_gate_up", str_array(qp.routed_gate_up));
  qv.set("routed_down", str_array(qp.routed_down));
  qv.set("shared", str_array(qp.shared));
  qv.set("token_embd", json::Value(qp.token_embd));
  qv.set("engram", json::Value(qp.engram));
  root.set("quant_profile", std::move(qv));

  if (engram) {
    json::Value ev = json::Value::object();
    ev.set("external", json::Value(engram->external));
    ev.set("filename", json::Value(engram->filename));
    ev.set("type", json::Value(engram->type));
    ev.set("cache_bytes", json::Value((long long)engram->cache_bytes));
    ev.set("mode", json::Value(engram->mode));
    ev.set("threads", json::Value(engram->threads));
    ev.set("nocache", json::Value(engram->nocache));
    ev.set("row_bytes", json::Value((long long)engram->row_bytes));
    ev.set("n_rows", json::Value((long long)engram->n_rows));
    root.set("engram", std::move(ev));
  }

  if (dense) {
    json::Value dv = json::Value::object();
    dv.set("bytes", json::Value((long long)dense->bytes));
    dv.set("arena_bytes", json::Value((long long)dense->arena_bytes));
    dv.set("locked", json::Value(dense->locked));
    dv.set("token_embd_resident", json::Value(dense->token_embd_resident));
    root.set("dense_weights", std::move(dv));
  }

  return root;
}

json::Value build_engram_stats_json(const EngramStats& st) {
  json::Value ev = json::Value::object();
  ev.set("requests", json::Value((long long)st.requests));
  ev.set("rows", json::Value((long long)st.rows));
  ev.set("unique", json::Value((long long)st.unique));
  ev.set("cache_hits", json::Value((long long)st.cache_hits));
  const double hit_rate = st.unique > 0 ? (double)st.cache_hits / (double)st.unique : 0.0;
  ev.set("hit_rate", json::Value(hit_rate));
  ev.set("reads", json::Value((long long)st.reads));
  ev.set("bytes_read", json::Value((long long)st.bytes_read));
  ev.set("fetch_ms", json::Value(st.fetch_ms));
  return ev;
}

json::Value build_memory_stats_json(const MemStatus& cur, const MemStatus& base, bool model_pressure) {
  const bool swap_pressure = cur.swap_used > base.swap_used + (128ull << 20);
  const bool comp_pressure = cur.compressed > base.compressed + (1024ull << 20);
  std::vector<std::string> pressure_reasons;
  if (swap_pressure) pressure_reasons.push_back("swap");
  if (comp_pressure) pressure_reasons.push_back("compressed");
  if (model_pressure) pressure_reasons.push_back("model");
  const bool pressure = !pressure_reasons.empty();
  const long long swap_delta = (long long)cur.swap_used - (long long)base.swap_used;
  const long long compressed_delta = (long long)cur.compressed - (long long)base.compressed;

  json::Value mv = json::Value::object();
  mv.set("total", json::Value((long long)cur.total));
  mv.set("available", json::Value((long long)cur.available));
  mv.set("wired", json::Value((long long)cur.wired));
  mv.set("compressed", json::Value((long long)cur.compressed));
  mv.set("swap_used", json::Value((long long)cur.swap_used));
  mv.set("swap_total", json::Value((long long)cur.swap_total));
  mv.set("self_rss", json::Value((long long)cur.self_rss));
  mv.set("self_footprint", json::Value((long long)cur.self_footprint));
  mv.set("pressure", json::Value(pressure));
  mv.set("pressure_reasons", str_array(pressure_reasons));
  mv.set("swap_delta", json::Value(swap_delta));
  mv.set("compressed_delta", json::Value(compressed_delta));
  return mv;
}

json::Value build_vision_stats_json(const VisionStats& st) {
  json::Value vv = json::Value::object();
  vv.set("loaded", json::Value(st.loaded));
  vv.set("proj_dim", json::Value((long long)st.proj_dim));
  vv.set("max_image_tokens", json::Value((long long)st.max_image_tokens));
  vv.set("last_images", json::Value((long long)st.last_images));
  vv.set("last_tokens", json::Value((long long)st.last_tokens));
  vv.set("last_encode_ms", json::Value(st.last_encode_ms));
  vv.set("total_images", json::Value(st.total_images));
  vv.set("total_encode_ms", json::Value(st.total_encode_ms));
  return vv;
}

double compute_decode_tok_s(int generated_n, double decode_ms) {
  return (generated_n >= 2 && std::isfinite(decode_ms) && decode_ms >= 1.0)
             ? (double)generated_n / (decode_ms / 1e3)
             : 0.0;
}

}  // namespace ms::ds41
