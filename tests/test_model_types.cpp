// Unit tests for quant/arch capability predicates and fail-fast ds41::validate_gguf_types() model validation.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "gguf/gguf.hpp"
#include "kernels/arch.hpp"
#include "kernels/quant.hpp"
#include "model/ds41.hpp"

using namespace ms;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      std::abort();                                                                      \
    }                                                                                    \
  } while (0)

namespace {

struct TensorSpec {
  std::string name;
  GType type;
  std::vector<uint64_t> dims = {256};
};

struct TempFile {
  std::string path;
  explicit TempFile(std::string p) : path(std::move(p)) {}
  ~TempFile() { if (!path.empty()) unlink(path.c_str()); }
};

struct KvI64Spec {
  std::string key;
  int64_t val;
};

void write_synth_gguf(const std::string& path, const std::vector<TensorSpec>& specs,
                      const std::vector<KvI64Spec>& kvs = {}) {
  std::vector<uint8_t> buf;
  auto put_raw = [&](const void* p, size_t n) {
    const auto* b = (const uint8_t*)p;
    buf.insert(buf.end(), b, b + n);
  };
  auto put_u32 = [&](uint32_t v) { put_raw(&v, 4); };
  auto put_u64 = [&](uint64_t v) { put_raw(&v, 8); };
  auto put_i64 = [&](int64_t v) { put_raw(&v, 8); };

  put_raw("GGUF", 4);
  put_u32(3);
  put_u64((uint64_t)specs.size());
  put_u64((uint64_t)kvs.size());
  for (const auto& kv : kvs) {
    put_u64((uint64_t)kv.key.size());
    put_raw(kv.key.data(), kv.key.size());
    put_u32((uint32_t)KvType::I64);
    put_i64(kv.val);
  }
  uint64_t max_bytes = 2048;  // >= type_bytes(t, 256) for every GType
  for (const auto& s : specs) {
    put_u64((uint64_t)s.name.size());
    put_raw(s.name.data(), s.name.size());
    put_u32((uint32_t)s.dims.size());
    uint64_t nelem = 1;
    for (uint64_t d : s.dims) {
      put_u64(d);
      nelem *= d;
    }
    put_u32((uint32_t)s.type);
    put_u64(0);     // relative offset
    const uint64_t nb = type_bytes(s.type, nelem);
    if (nb > max_bytes) max_bytes = nb;
  }
  while (buf.size() % 32 != 0) buf.push_back(0);

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  CHECK(out.good());
  out.write((const char*)buf.data(), (std::streamsize)buf.size());
  if (max_bytes > 0) {
    out.seekp((std::streamoff)(buf.size() + max_bytes - 1));
    const char zero = 0;
    out.write(&zero, 1);
  }
  CHECK(out.good());
}

void add_layer_specs(std::vector<TensorSpec>& s, const ds41::Config& cfg, int l, GType lin, GType sh, GType rg,
                     GType ru, GType rd, bool with_vl_bias) {
  auto n = [&](const char* suf) { return "blk." + std::to_string(l) + "." + suf; };
  s.push_back({n("attn_q_a.weight"), lin, {5120, 1280}});
  s.push_back({n("attn_q_b.weight"), lin, {1280, 32768}});
  s.push_back({n("attn_kv.weight"), lin, {5120, 512}});
  s.push_back({n("attn_output_a.weight"), lin, {4096, 8192}});
  s.push_back({n("attn_output_b.weight"), lin, {8192, 5120}});

  s.push_back({n("attn_norm.weight"), GType::F32, {5120}});
  s.push_back({n("ffn_norm.weight"), GType::F32, {5120}});
  s.push_back({n("attn_q_a_norm.weight"), GType::F32, {1280}});
  s.push_back({n("attn_kv_a_norm.weight"), GType::F32, {512}});
  s.push_back({n("attn_sinks.weight"), GType::F32, {64}});
  s.push_back({n("hc_attn_fn.weight"), GType::F32, {20480, 24}});
  s.push_back({n("hc_attn_scale.weight"), GType::F32, {3}});
  s.push_back({n("hc_attn_base.weight"), GType::F32, {24}});
  s.push_back({n("hc_ffn_fn.weight"), GType::F32, {20480, 24}});
  s.push_back({n("hc_ffn_scale.weight"), GType::F32, {3}});
  s.push_back({n("hc_ffn_base.weight"), GType::F32, {24}});

  s.push_back({n("ffn_gate_inp.weight"), GType::F32, {5120, 384}});
  s.push_back({n("exp_probs_b.bias"), GType::F32, {384}});
  if (with_vl_bias) s.push_back({n("exp_probs_b_vl.bias"), GType::F32, {384}});

  s.push_back({n("ffn_gate_shexp.weight"), sh, {5120, 2304}});
  s.push_back({n("ffn_up_shexp.weight"), sh, {5120, 2304}});
  s.push_back({n("ffn_down_shexp.weight"), sh, {2304, 5120}});
  s.push_back({n("ffn_gate_exps.weight"), rg, {5120, 2304, 384}});
  s.push_back({n("ffn_up_exps.weight"), ru, {5120, 2304, 384}});
  s.push_back({n("ffn_down_exps.weight"), rd, {2304, 5120, 384}});

  if (cfg.is_kv_source(l)) {
    s.push_back({n("attn_compressor_kv.weight"), GType::BF16, {5120, 512}});
    if (l < (int)cfg.compress_ratio.size() && cfg.compress_ratio[l] > 1) {
      s.push_back({n("attn_compressor_gate.weight"), GType::BF16, {5120, 512}});
    }
    s.push_back({n("attn_compressor_norm.weight"), GType::F32, {512}});
    s.push_back({n("indexer.attn_k.weight"), GType::Q8_0, {512, 128}});
    s.push_back({n("indexer.k_norm.weight"), GType::F32, {128}});
  }
  if (cfg.is_index_source(l)) {
    s.push_back({n("indexer.attn_q_b.weight"), GType::BF16, {1280, 4096}});
    s.push_back({n("indexer.proj.weight"), GType::BF16, {5120, 32}});
  }
  if (cfg.is_engram(l)) {
    s.push_back({n("engram_kv.weight"), GType::Q6_K, {6144, 25600}});
    s.push_back({n("engram_gate.weight"), GType::F32, {5120, 4}});
  }
}

std::vector<TensorSpec> make_valid_three_layer_specs() {
  const ds41::Config cfg;
  std::vector<TensorSpec> s = {
      {"token_embd.weight", GType::Q8_0, {5120, 129280}},
      {"per_layer_token_embd.weight", GType::IQ4_NL, {256, 1024}},
      {"output.weight", GType::Q6_K, {5120, 129280}},
      {"output_norm.weight", GType::F32, {5120}},
  };
  // Layer 0: plain layer, mimics UD-IQ1_M L20..L26 (IQ2_XXS gate/up + IQ2_S down, Q8_0 shared, VL bias present).
  add_layer_specs(s, cfg, 0, GType::Q6_K, GType::Q8_0, GType::IQ2_XXS, GType::IQ2_XXS, GType::IQ2_S, true);
  // Layer 1: Engram layer, IQ3_XXS/IQ3_S routed, BF16 shared, optional VL bias omitted.
  add_layer_specs(s, cfg, 1, GType::Q5_K, GType::BF16, GType::IQ3_XXS, GType::IQ3_XXS, GType::IQ3_S, false);
  // Layer 2: ratio-2 KV-source + Index-source layer, IQ1_S/IQ2_XXS routed, Q6_K shared.
  add_layer_specs(s, cfg, 2, GType::Q6_K, GType::Q6_K, GType::IQ1_S, GType::IQ1_S, GType::IQ2_XXS, true);
  return s;
}

std::vector<TensorSpec> make_valid_full_specs() {
  const ds41::Config cfg;
  std::vector<TensorSpec> s = {
      {"token_embd.weight", GType::Q6_K, {5120, 129280}},
      {"per_layer_token_embd.weight", GType::IQ4_NL, {256, 1024}},
      {"output.weight", GType::Q6_K, {5120, 129280}},
      {"output_norm.weight", GType::F32, {5120}},
  };
  for (int l = 0; l < cfg.n_layers; l++) {
    add_layer_specs(s, cfg, l, l < 27 ? GType::Q6_K : GType::Q5_K,
                    (l >= 14 && l < 27) ? GType::Q8_0 : GType::Q6_K, GType::IQ1_S, GType::IQ1_S,
                    l < 20 ? GType::IQ1_S : GType::IQ2_XXS, (l % 2) == 0);
  }
  return s;
}

void set_type(std::vector<TensorSpec>& specs, const std::string& name, GType t) {
  for (auto& s : specs) {
    if (s.name == name) { s.type = t; return; }
  }
  CHECK(false && "tensor name not found in specs");
}

void set_dims(std::vector<TensorSpec>& specs, const std::string& name, std::vector<uint64_t> dims) {
  for (auto& s : specs) {
    if (s.name == name) { s.dims = std::move(dims); return; }
  }
  CHECK(false && "tensor name not found in specs");
}

void erase_tensor(std::vector<TensorSpec>& specs, const std::string& name) {
  for (auto it = specs.begin(); it != specs.end(); ++it) {
    if (it->name == name) { specs.erase(it); return; }
  }
  CHECK(false && "tensor name not found in specs");
}

bool contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
}

void test_config_invariants() {
  const ds41::Config cfg;
  CHECK(cfg.n_layers == 40);
  CHECK(cfg.n_experts == 384);
  CHECK(cfg.dim == 5120);
  CHECK(cfg.vocab == 129280);
  CHECK(cfg.norm_eps == 1e-20f);
  CHECK((int)cfg.compress_ratio.size() == cfg.n_layers);

  for (int l = 0; l < cfg.n_layers; l++) {
    const int expected_ratio = l < 2 ? 0 : (l < 20 ? 2 : 1);
    CHECK(cfg.compress_ratio[l] == expected_ratio);

    const bool expected_kv = (l == 2 || l == 8 || l == 14 || l == 20);
    const bool expected_idx = (l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36);
    const bool expected_engram = (l == 1 || l == 14);
    CHECK(cfg.is_kv_source(l) == expected_kv);
    CHECK(cfg.is_index_source(l) == expected_idx);
    CHECK(cfg.is_engram(l) == expected_engram);
  }

  for (int out_of_range : {-1, cfg.n_layers}) {
    CHECK(!cfg.is_kv_source(out_of_range));
    CHECK(!cfg.is_index_source(out_of_range));
    CHECK(!cfg.is_engram(out_of_range));
  }
}

void test_predicates() {
  using q::QType;

  // matvec_supported
  for (QType t : {QType::F32, QType::F16, QType::BF16, QType::Q4_0, QType::Q8_0, QType::Q2_K, QType::Q3_K,
                  QType::Q4_K, QType::Q5_K, QType::Q6_K, QType::IQ1_S, QType::IQ1_M, QType::IQ2_XXS, QType::IQ2_XS,
                  QType::IQ2_S, QType::IQ3_XXS, QType::IQ3_S, QType::MXFP4, QType::Q1_0}) {
    CHECK(q::matvec_supported(t));
  }
  for (QType t : {QType::IQ4_NL, (QType)GType::Q4_1, (QType)GType::IQ4_XS, (QType)GType::F8_E4M3, (QType)999}) {
    CHECK(!q::matvec_supported(t));
  }

  // matvec_exact_supported matches Q_MVB_INST in quant_mv.metal (dense, Q8_0, K-quants, MXFP4)
  for (QType t : {QType::F32, QType::F16, QType::BF16, QType::Q8_0, QType::Q2_K, QType::Q3_K, QType::Q4_K,
                  QType::Q5_K, QType::Q6_K, QType::MXFP4}) {
    CHECK(q::matvec_exact_supported(t));
  }
  for (QType t : {QType::Q4_0, QType::IQ1_S, QType::IQ1_M, QType::IQ2_XXS, QType::IQ2_XS, QType::IQ2_S,
                  QType::IQ3_XXS, QType::IQ3_S, QType::Q1_0, QType::IQ4_NL, (QType)GType::IQ4_XS, (QType)999}) {
    CHECK(!q::matvec_exact_supported(t));
  }

  // matmul_supported matches quant_mm.metal (all matvec types except Q4_0)
  for (QType t : {QType::F32, QType::F16, QType::BF16, QType::Q8_0, QType::Q2_K, QType::Q3_K, QType::Q4_K,
                  QType::Q5_K, QType::Q6_K, QType::IQ1_S, QType::IQ1_M, QType::IQ2_XXS, QType::IQ2_XS, QType::IQ2_S,
                  QType::IQ3_XXS, QType::IQ3_S, QType::MXFP4, QType::Q1_0}) {
    CHECK(q::matmul_supported(t));
  }
  for (QType t : {QType::Q4_0, QType::IQ4_NL, (QType)GType::IQ4_XS, (QType)GType::F8_E4M3, (QType)999}) {
    CHECK(!q::matmul_supported(t));
  }

  // moe_routed_supported
  for (QType t : {QType::IQ1_S, QType::IQ1_M, QType::IQ2_XXS, QType::IQ2_XS, QType::IQ2_S, QType::IQ3_XXS,
                  QType::IQ3_S, QType::Q2_K, QType::Q3_K, QType::Q4_K, QType::MXFP4, QType::Q1_0}) {
    CHECK(q::moe_routed_supported(t));
  }
  for (QType t : {QType::Q5_K, QType::Q6_K, QType::Q8_0, QType::F32, QType::F16, QType::BF16, QType::Q4_0,
                  QType::IQ4_NL, (QType)GType::IQ4_XS, (QType)GType::F8_E4M3, (QType)999}) {
    CHECK(!q::moe_routed_supported(t));
  }

  // moe_shared_supported
  for (QType t : {QType::Q5_K, QType::Q6_K, QType::Q8_0, QType::BF16}) {
    CHECK(q::moe_shared_supported(t));
  }
  for (QType t : {QType::IQ1_S, QType::IQ1_M, QType::IQ2_XXS, QType::IQ2_XS, QType::IQ2_S, QType::IQ3_XXS,
                  QType::IQ3_S, QType::Q1_0, QType::Q2_K, QType::Q3_K, QType::Q4_K, QType::MXFP4, QType::F32,
                  QType::F16, QType::Q4_0, QType::IQ4_NL, (QType)GType::IQ4_XS, (QType)999}) {
    CHECK(!q::moe_shared_supported(t));
  }

  // arch::embed_supported
  for (int g : {(int)GType::Q6_K, (int)GType::Q5_K, (int)GType::Q8_0, (int)GType::BF16, (int)GType::F16}) {
    CHECK(arch::embed_supported(g));
  }
  for (int g : {(int)GType::Q4_K, (int)GType::IQ2_S, (int)GType::IQ3_S, (int)GType::IQ4_NL, (int)GType::Q1_0,
                (int)GType::F32, (int)GType::F8_E4M3, 999}) {
    CHECK(!arch::embed_supported(g));
  }

  // arch::engram_row_supported
  for (int g : {(int)GType::IQ4_NL, (int)GType::Q4_K, (int)GType::Q3_K, (int)GType::Q2_K, (int)GType::Q5_K,
                (int)GType::Q6_K, (int)GType::Q8_0, (int)GType::BF16, (int)GType::F8_E4M3}) {
    CHECK(arch::engram_row_supported(g));
  }
  for (int g : {(int)GType::F16, (int)GType::F32, (int)GType::IQ1_S, (int)GType::IQ2_S, (int)GType::IQ3_S,
                (int)GType::Q1_0, (int)GType::IQ4_XS, 999}) {
    CHECK(!arch::engram_row_supported(g));
  }
}

void test_validate_gguf_types() {
  const std::string pid = std::to_string((long)getpid());
  TempFile tmp("/tmp/macseek_test_model_types_" + pid + ".gguf");
  TempFile tmp_eng("/tmp/macseek_test_model_types_eng_" + pid + ".gguf");

  auto make_kvs = [](int n_layers, int n_experts = 384) -> std::vector<KvI64Spec> {
    return {{"deepseek41.block_count", n_layers}, {"deepseek41.expert_count", n_experts}};
  };
  auto run_kvs = [&](const std::vector<TensorSpec>& specs, const std::vector<KvI64Spec>& kvs, int n_layers,
                     std::string* err) {
    write_synth_gguf(tmp.path, specs, kvs);
    Gguf g(std::vector<std::string>{tmp.path});
    return ds41::validate_gguf_types(g, n_layers, err);
  };
  auto run = [&](const std::vector<TensorSpec>& specs, int n_layers, std::string* err) {
    return run_kvs(specs, make_kvs(n_layers), n_layers, err);
  };
  auto run_ext = [&](const std::vector<TensorSpec>& specs, const std::vector<TensorSpec>& eng_specs, int n_layers,
                     std::string* err) {
    write_synth_gguf(tmp.path, specs, make_kvs(n_layers));
    write_synth_gguf(tmp_eng.path, eng_specs);
    Gguf g(std::vector<std::string>{tmp.path});
    Gguf eg(std::vector<std::string>{tmp_eng.path});
    return ds41::validate_gguf_types(g, n_layers, err, &eg);
  };

  // 1. Valid 3-layer layout passes (plain L0, Engram L1 without VL bias, KV/Index source L2) and clears stale error.
  {
    auto specs = make_valid_three_layer_specs();
    std::string err = "stale";
    CHECK(run(specs, 3, &err));
    CHECK(err.empty());
    CHECK(run(specs, 3, nullptr));
  }

  // 1b. Q1_0 routed experts pass.
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.1.ffn_gate_exps.weight", GType::Q1_0);
    set_type(specs, "blk.1.ffn_up_exps.weight", GType::Q1_0);
    set_type(specs, "blk.1.ffn_down_exps.weight", GType::Q1_0);
    std::string err;
    CHECK(run(specs, 3, &err));
  }

  // 2. Invalid layer count fails.
  {
    auto specs = make_valid_three_layer_specs();
    std::string err;
    CHECK(!run(specs, 0, &err));
    CHECK(!err.empty());
  }

  // 3. Valid indexer.attn_k variants (BF16, Q8_0, F16, F32) all pass on KV-source layer 2.
  for (GType t : {GType::BF16, GType::Q8_0, GType::F16, GType::F32}) {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.2.indexer.attn_k.weight", t);
    std::string err;
    CHECK(run(specs, 3, &err));
  }

  // 4. Valid token_embd and per_layer_token_embd variants all pass.
  for (GType t : {GType::Q6_K, GType::Q5_K, GType::Q8_0, GType::BF16, GType::F16}) {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "token_embd.weight", t);
    std::string err;
    CHECK(run(specs, 3, &err));
  }
  for (GType t : {GType::IQ4_NL, GType::Q4_K, GType::Q3_K, GType::Q2_K, GType::Q5_K, GType::Q6_K, GType::Q8_0,
                  GType::BF16, GType::F8_E4M3}) {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "per_layer_token_embd.weight", t);
    std::string err;
    CHECK(run(specs, 3, &err));
  }

  // 5. External Engram GGUF: missing without engram_g fails; valid in engram_g passes; unsupported/missing fails.
  {
    auto specs = make_valid_three_layer_specs();
    erase_tensor(specs, "per_layer_token_embd.weight");
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "per_layer_token_embd.weight"));

    std::vector<TensorSpec> valid_eng = {{"per_layer_token_embd.weight", GType::F8_E4M3, {256, 512}}};
    CHECK(run_ext(specs, valid_eng, 3, &err));
    CHECK(err.empty());

    std::vector<TensorSpec> bad_eng = {{"per_layer_token_embd.weight", GType::IQ4_XS, {256, 512}}};
    CHECK(!run_ext(specs, bad_eng, 3, &err));
    CHECK(contains(err, "per_layer_token_embd.weight"));
    CHECK(contains(err, "IQ4_XS"));
    CHECK(contains(err, "23"));

    std::vector<TensorSpec> bad_eng_shape = {{"per_layer_token_embd.weight", GType::IQ4_NL, {128, 512}}};
    CHECK(!run_ext(specs, bad_eng_shape, 3, &err));
    CHECK(contains(err, "per_layer_token_embd.weight"));

    std::vector<TensorSpec> empty_eng = {{"other.weight", GType::F32}};
    CHECK(!run_ext(specs, empty_eng, 3, &err));
    CHECK(contains(err, "per_layer_token_embd.weight"));
  }

  // 6. Unsupported routed down expert (IQ4_XS = 23).
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.0.ffn_down_exps.weight", GType::IQ4_XS);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.ffn_down_exps.weight"));
    CHECK(contains(err, "IQ4_XS"));
    CHECK(contains(err, "23"));
    CHECK(!run(specs, 3, nullptr));
  }

  // 7. Unsupported routed gate/up expert (IQ4_NL = 20).
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.1.ffn_gate_exps.weight", GType::IQ4_NL);
    set_type(specs, "blk.1.ffn_up_exps.weight", GType::IQ4_NL);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.1.ffn_gate_exps.weight"));
    CHECK(contains(err, "IQ4_NL"));
    CHECK(contains(err, "20"));
  }

  // 8. Shared-only types used in routed expert (Q8_0 = 8, BF16 = 30).
  for (GType t : {GType::Q8_0, GType::BF16}) {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.0.ffn_down_exps.weight", t);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.ffn_down_exps.weight"));
    CHECK(contains(err, ms::type_name(t)));
    CHECK(contains(err, std::to_string((unsigned)t)));
  }

  // 9. Mismatched routed gate vs up (IQ1_S vs IQ2_S).
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.0.ffn_gate_exps.weight", GType::IQ1_S);
    set_type(specs, "blk.0.ffn_up_exps.weight", GType::IQ2_S);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.ffn_gate_exps.weight"));
    CHECK(contains(err, "blk.0.ffn_up_exps.weight"));
    CHECK(contains(err, "IQ1_S"));
    CHECK(contains(err, "IQ2_S"));
  }

  // 10. Unsupported shared expert (IQ2_S = 22).
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.0.ffn_gate_shexp.weight", GType::IQ2_S);
    set_type(specs, "blk.0.ffn_up_shexp.weight", GType::IQ2_S);
    set_type(specs, "blk.0.ffn_down_shexp.weight", GType::IQ2_S);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.ffn_gate_shexp.weight"));
    CHECK(contains(err, "IQ2_S"));
    CHECK(contains(err, "22"));
  }

  // 11. Mismatched shared expert types (gate/up Q8_0, down Q5_K; and gate Q8_0, up Q6_K).
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.0.ffn_down_shexp.weight", GType::Q5_K);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.ffn_down_shexp.weight"));
    CHECK(contains(err, "Q8_0"));
    CHECK(contains(err, "Q5_K"));
  }
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.0.ffn_up_shexp.weight", GType::Q6_K);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.ffn_up_shexp.weight"));
    CHECK(contains(err, "Q8_0"));
    CHECK(contains(err, "Q6_K"));
  }

  // 12. Unsupported token_embd.weight (Q4_K = 12).
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "token_embd.weight", GType::Q4_K);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "token_embd.weight"));
    CHECK(contains(err, "Q4_K"));
    CHECK(contains(err, "12"));
  }

  // 13. Unsupported per_layer_token_embd.weight (Q1_0 = 41).
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "per_layer_token_embd.weight", GType::Q1_0);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "per_layer_token_embd.weight"));
    CHECK(contains(err, "Q1_0"));
    CHECK(contains(err, "41"));
  }

  // 14. Unsupported dense linear weights: output.weight (IQ4_XS) and attn_q_b (Q4_0, no matmul kernel).
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "output.weight", GType::IQ4_XS);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "output.weight"));
    CHECK(contains(err, "IQ4_XS"));
  }
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.0.attn_q_b.weight", GType::Q4_0);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.attn_q_b.weight"));
    CHECK(contains(err, "Q4_0"));
    CHECK(contains(err, "2"));
  }

  // 15. Dense linear weights accept all q_mv_b types and reject IQ* / Q1_0 types (no q_mv_b verify kernel).
  for (GType t : {GType::F32, GType::F16, GType::BF16, GType::Q8_0, GType::Q2_K, GType::Q3_K, GType::Q4_K,
                  GType::Q5_K, GType::Q6_K, GType::MXFP4}) {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.0.attn_q_a.weight", t);
    std::string err;
    CHECK(run(specs, 3, &err));
  }
  for (GType t : {GType::IQ1_S, GType::IQ1_M, GType::IQ2_XXS, GType::IQ2_XS, GType::IQ2_S, GType::IQ3_XXS,
                  GType::IQ3_S, GType::Q1_0}) {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.0.attn_q_a.weight", t);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.attn_q_a.weight"));
    CHECK(contains(err, ms::type_name(t)));
    CHECK(contains(err, std::to_string((unsigned)t)));
  }
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "output.weight", GType::IQ2_S);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "output.weight"));
    CHECK(contains(err, "IQ2_S"));
    CHECK(contains(err, "22"));
  }

  // 16. Unsupported source-layer dense linear weights (engram_kv = IQ4_XS, IQ2_S, Q1_0 on Engram layer 1).
  for (GType t : {GType::IQ4_XS, GType::IQ2_S, GType::Q1_0}) {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.1.engram_kv.weight", t);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.1.engram_kv.weight"));
    CHECK(contains(err, ms::type_name(t)));
    CHECK(contains(err, std::to_string((unsigned)t)));
  }

  // 17. Unsupported indexer.attn_k.weight (Q6_K = 14) on KV-source layer 2.
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.2.indexer.attn_k.weight", GType::Q6_K);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.2.indexer.attn_k.weight"));
    CHECK(contains(err, "Q6_K"));
    CHECK(contains(err, "14"));
  }

  // 18. Unsupported non-F32 types across every raw-F32 role (norms, HC weights, sinks, biases, Engram gate).
  for (const char* name : {"output_norm.weight", "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight",
                           "blk.0.attn_q_a_norm.weight", "blk.0.attn_kv_a_norm.weight", "blk.0.attn_sinks.weight",
                           "blk.0.exp_probs_b.bias", "blk.0.exp_probs_b_vl.bias",
                           "blk.0.hc_attn_fn.weight", "blk.0.hc_attn_scale.weight", "blk.0.hc_attn_base.weight",
                           "blk.0.hc_ffn_fn.weight", "blk.0.hc_ffn_scale.weight", "blk.0.hc_ffn_base.weight",
                           "blk.1.engram_gate.weight", "blk.2.attn_compressor_norm.weight",
                           "blk.2.indexer.k_norm.weight"}) {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, name, GType::BF16);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, name));
    CHECK(contains(err, "BF16"));
    CHECK(contains(err, "30"));
  }

  // 18b. The router may be stored as F32 or BF16; other types must still be rejected.
  {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.0.ffn_gate_inp.weight", GType::BF16);
    std::string err;
    CHECK(run(specs, 3, &err));
  }
  for (GType bad : {GType::F16, GType::Q8_0, GType::IQ1_S}) {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.0.ffn_gate_inp.weight", bad);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.ffn_gate_inp.weight"));
    CHECK(contains(err, type_name(bad)));
  }

  // 18c. Router and bias shape checks reject wrong dimensions / short biases.
  for (const auto& bad_dims : std::vector<std::vector<uint64_t>>{{256}, {5120, 383}, {2560, 384}, {5120, 384, 1}}) {
    auto specs = make_valid_three_layer_specs();
    set_dims(specs, "blk.0.ffn_gate_inp.weight", bad_dims);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.ffn_gate_inp.weight"));
  }
  for (uint64_t bad_len : {256ull, 383ull}) {
    auto specs = make_valid_three_layer_specs();
    set_dims(specs, "blk.0.exp_probs_b.bias", {bad_len});
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.exp_probs_b.bias"));
  }
  for (uint64_t bad_len : {256ull, 383ull}) {
    auto specs = make_valid_three_layer_specs();
    set_dims(specs, "blk.0.exp_probs_b_vl.bias", {bad_len});
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.exp_probs_b_vl.bias"));
  }

  // 19. Missing required tensors (MoE, raw F32, and source-layer projections/norms).
  for (const char* name : {"blk.1.ffn_down_exps.weight", "output_norm.weight", "blk.0.attn_norm.weight",
                           "blk.0.hc_attn_fn.weight", "blk.0.exp_probs_b.bias", "blk.1.engram_kv.weight",
                           "blk.1.engram_gate.weight", "blk.2.attn_compressor_kv.weight",
                           "blk.2.attn_compressor_gate.weight", "blk.2.attn_compressor_norm.weight",
                           "blk.2.indexer.attn_k.weight", "blk.2.indexer.k_norm.weight",
                           "blk.2.indexer.attn_q_b.weight", "blk.2.indexer.proj.weight"}) {
    auto specs = make_valid_three_layer_specs();
    erase_tensor(specs, name);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, name));
  }

  // 20. Optional tensors present on non-source layers still have their types validated.
  {
    auto specs = make_valid_three_layer_specs();
    specs.push_back({"blk.0.attn_compressor_gate.weight", GType::IQ4_XS});
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.attn_compressor_gate.weight"));
    CHECK(contains(err, "IQ4_XS"));
  }
  {
    auto specs = make_valid_three_layer_specs();
    specs.push_back({"blk.0.engram_gate.weight", GType::F16});
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.engram_gate.weight"));
    CHECK(contains(err, "F16"));
  }

  // 21. Full 40-layer DeepSeek-V4.1-Flash layout passes (ratio-1 layer 20 omits attn_compressor_gate.weight;
  // index-only layers 24/28/32/36 omit compressor/indexer.attn_k/k_norm) and rejects missing index-only projections.
  {
    auto specs = make_valid_full_specs();
    std::string err;
    CHECK(run(specs, 40, &err));
    CHECK(err.empty());

    // Present optional attn_compressor_gate on ratio-1 layer 20 is validated if present.
    auto bad_l20_gate = specs;
    bad_l20_gate.push_back({"blk.20.attn_compressor_gate.weight", GType::IQ2_S});
    CHECK(!run(bad_l20_gate, 40, &err));
    CHECK(contains(err, "blk.20.attn_compressor_gate.weight"));
    CHECK(contains(err, "IQ2_S"));

    // Missing required indexer projection on index-only source layer 24 fails.
    for (const char* name : {"blk.24.indexer.attn_q_b.weight", "blk.24.indexer.proj.weight",
                             "blk.20.attn_compressor_kv.weight", "blk.14.engram_kv.weight"}) {
      auto missing = specs;
      erase_tensor(missing, name);
      CHECK(!run(missing, 40, &err));
      CHECK(contains(err, name));
    }
  }

  // 22. Metadata count validation: missing or mismatched block_count / expert_count fails.
  {
    auto specs = make_valid_three_layer_specs();
    std::string err;
    CHECK(!run_kvs(specs, {}, 3, &err));
    CHECK(contains(err, "deepseek41.block_count"));

    CHECK(!run_kvs(specs, {{"deepseek41.block_count", 2}, {"deepseek41.expert_count", 384}}, 3, &err));
    CHECK(contains(err, "deepseek41.block_count"));

    CHECK(!run_kvs(specs, {{"deepseek41.block_count", 3}}, 3, &err));
    CHECK(contains(err, "deepseek41.expert_count"));

    CHECK(!run_kvs(specs, {{"deepseek41.block_count", 3}, {"deepseek41.expert_count", 128}}, 3, &err));
    CHECK(contains(err, "deepseek41.expert_count"));
  }

  // 23. BF16 indexer.attn_k.weight shape validation rejects non-[512, 128] shapes.
  for (const auto& bad_dims : std::vector<std::vector<uint64_t>>{{256, 128}, {512, 64}, {512, 128, 1}}) {
    auto specs = make_valid_three_layer_specs();
    set_type(specs, "blk.2.indexer.attn_k.weight", GType::BF16);
    set_dims(specs, "blk.2.indexer.attn_k.weight", bad_dims);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.2.indexer.attn_k.weight"));
  }

  // 24. per_layer_token_embd.weight rejects wrong ne[0] and non-2D ranks.
  for (const auto& bad_dims : std::vector<std::vector<uint64_t>>{{128, 1024}, {512, 1024}, {256}, {256, 1024, 1}}) {
    auto specs = make_valid_three_layer_specs();
    set_dims(specs, "per_layer_token_embd.weight", bad_dims);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "per_layer_token_embd.weight"));
  }

  // 25. attn_output_a.weight accepts 3D [4096, r, g] with r*g == 8192 and rejects invalid 2D/3D shapes.
  {
    auto specs = make_valid_three_layer_specs();
    set_dims(specs, "blk.0.attn_output_a.weight", {4096, 128, 64});
    std::string err;
    CHECK(run(specs, 3, &err));
  }
  for (const auto& bad_dims :
       std::vector<std::vector<uint64_t>>{{4096, 4096}, {2048, 8192}, {4096, 128, 63}, {2048, 128, 64}, {4096}}) {
    auto specs = make_valid_three_layer_specs();
    set_dims(specs, "blk.0.attn_output_a.weight", bad_dims);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, "blk.0.attn_output_a.weight"));
  }

  // 26. Wrong ranks or shapes across global, per-layer linear/F32, shared, and 3D routed expert tensors.
  const std::vector<std::pair<const char*, std::vector<uint64_t>>> bad_shapes = {
      {"token_embd.weight", {5120, 1000}},
      {"output.weight", {2560, 129280}},
      {"output_norm.weight", {2560}},
      {"blk.0.attn_q_a.weight", {5120, 1024}},
      {"blk.0.attn_norm.weight", {5120, 1}},
      {"blk.0.hc_attn_fn.weight", {20480, 16}},
      {"blk.0.hc_attn_scale.weight", {4}},
      {"blk.1.engram_kv.weight", {6144, 12800}},
      {"blk.1.engram_gate.weight", {5120, 2}},
      {"blk.2.attn_compressor_kv.weight", {5120, 256}},
      {"blk.0.ffn_gate_shexp.weight", {5120, 2048}},
      {"blk.0.ffn_down_shexp.weight", {2304, 2560}},
      {"blk.0.ffn_gate_exps.weight", {5120, 2304, 128}},
      {"blk.0.ffn_gate_exps.weight", {5120, 2304}},
      {"blk.0.ffn_down_exps.weight", {2304, 5120, 383}},
  };
  for (const auto& [name, dims] : bad_shapes) {
    auto specs = make_valid_three_layer_specs();
    set_dims(specs, name, dims);
    std::string err;
    CHECK(!run(specs, 3, &err));
    CHECK(contains(err, name));
  }
}

}  // namespace

int main() {
  test_config_invariants();
  test_predicates();
  test_validate_gguf_types();
  printf("test_model_types: all checks OK\n");
  return 0;
}
