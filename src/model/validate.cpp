// Portable GGUF tensor quantization validation for DeepSeek-V4.1-Flash.
#include "model/ds41.hpp"

#include <cstdio>
#include <string>

#include "gguf/gguf.hpp"
#include "kernels/arch.hpp"
#include "kernels/quant.hpp"

namespace ms::ds41 {

using q::QType;

static std::string ln(int l, const char* s) { char b[128]; snprintf(b, sizeof b, "blk.%d.%s", l, s); return b; }

bool validate_gguf_types(const Gguf& g, int n_layers, std::string* err, const Gguf* engram_g) {
  if (err) err->clear();
  auto fail = [&](const std::string& msg) -> bool {
    if (err) *err = msg;
    return false;
  };
  auto fmt_type = [](GType gt) -> std::string {
    char buf[64];
    snprintf(buf, sizeof buf, "%s (%u)", type_name(gt), (unsigned)gt);
    return buf;
  };
  auto fmt_shape = [](const TensorInfo* t) -> std::string {
    std::string s = std::to_string(t->n_dims) + "D [";
    const int nd = t->n_dims < 0 ? 0 : (t->n_dims > 4 ? 4 : t->n_dims);
    for (int d = 0; d < nd; d++) {
      if (d) s += ", ";
      s += std::to_string(t->ne[d]);
    }
    return s + "]";
  };
  auto check_shape1 = [&](const TensorInfo* t, int64_t d0) -> bool {
    if (t->n_dims != 1 || t->ne[0] != d0) {
      return fail("invalid tensor shape for '" + t->name + "': expected [" + std::to_string(d0) + "], got " +
                  fmt_shape(t));
    }
    return true;
  };
  auto check_shape2 = [&](const TensorInfo* t, int64_t d0, int64_t d1) -> bool {
    if (t->n_dims != 2 || t->ne[0] != d0 || t->ne[1] != d1) {
      return fail("invalid tensor shape for '" + t->name + "': expected [" + std::to_string(d0) + ", " +
                  std::to_string(d1) + "], got " + fmt_shape(t));
    }
    return true;
  };
  auto check_shape3 = [&](const TensorInfo* t, int64_t d0, int64_t d1, int64_t d2) -> bool {
    if (t->n_dims != 3 || t->ne[0] != d0 || t->ne[1] != d1 || t->ne[2] != d2) {
      return fail("invalid tensor shape for '" + t->name + "': expected [" + std::to_string(d0) + ", " +
                  std::to_string(d1) + ", " + std::to_string(d2) + "], got " + fmt_shape(t));
    }
    return true;
  };
  auto check_linear = [&](const TensorInfo* t) -> bool {
    const QType qt = (QType)(int)t->type;
    if (!q::matvec_supported(qt) || !q::matvec_exact_supported(qt) || !q::matmul_supported(qt)) {
      return fail("unsupported linear tensor type for '" + t->name + "': " + fmt_type(t->type));
    }
    return true;
  };
  auto check_linear_2d = [&](int64_t d0, int64_t d1) {
    return [&, d0, d1](const TensorInfo* t) -> bool {
      return check_linear(t) && check_shape2(t, d0, d1);
    };
  };
  auto check_attn_output_a = [&](const TensorInfo* t) -> bool {
    if (!check_linear(t)) return false;
    const bool ok_2d = (t->n_dims == 2 && t->ne[0] == 4096 && t->ne[1] == 8192);
    const bool ok_3d = (t->n_dims == 3 && t->ne[0] == 4096 && t->ne[1] > 0 && t->ne[2] > 0 &&
                        t->ne[1] <= 8192 && t->ne[2] <= 8192 && t->ne[1] * t->ne[2] == 8192);
    if (!ok_2d && !ok_3d) {
      return fail("invalid tensor shape for '" + t->name +
                  "': expected [4096, 8192] or 3D [4096, r, g] with r*g == 8192, got " + fmt_shape(t));
    }
    return true;
  };
  auto check_f32 = [&](const TensorInfo* t) -> bool {
    if (t->type != GType::F32) {
      return fail("unsupported F32 tensor type for '" + t->name + "': " + fmt_type(t->type) + " (expected: F32)");
    }
    return true;
  };
  auto check_f32_1d = [&](int64_t d0) {
    return [&, d0](const TensorInfo* t) -> bool {
      return check_f32(t) && check_shape1(t, d0);
    };
  };
  auto check_f32_2d = [&](int64_t d0, int64_t d1) {
    return [&, d0, d1](const TensorInfo* t) -> bool {
      return check_f32(t) && check_shape2(t, d0, d1);
    };
  };
  const Config cfg;
  auto check_router = [&](const TensorInfo* t) -> bool {
    if (t->type != GType::F32 && t->type != GType::BF16) {
      return fail("unsupported router tensor type for '" + t->name + "': " + fmt_type(t->type) +
                  " (supported: F32, BF16)");
    }
    if (t->n_dims != 2 || t->ne[0] != cfg.dim || t->ne[1] != cfg.n_experts) {
      return fail("invalid router tensor shape for '" + t->name + "': expected [" + std::to_string(cfg.dim) + ", " +
                  std::to_string(cfg.n_experts) + "], got " + fmt_shape(t));
    }
    return true;
  };
  auto check_bias = [&](const TensorInfo* t) -> bool {
    if (!check_f32(t)) return false;
    if (t->n_dims != 1 || t->ne[0] != cfg.n_experts) {
      return fail("invalid router bias shape for '" + t->name + "': expected [" + std::to_string(cfg.n_experts) +
                  "], got " + fmt_shape(t));
    }
    return true;
  };
  auto check_idx_k = [&](const TensorInfo* t) -> bool {
    if (t->type != GType::BF16 && t->type != GType::Q8_0 && t->type != GType::F16 && t->type != GType::F32) {
      return fail("unsupported indexer.attn_k tensor type for '" + t->name + "': " + fmt_type(t->type) +
                  " (supported: BF16, Q8_0, F16, F32)");
    }
    return check_shape2(t, 512, 128);
  };
  auto req = [&](const std::string& name) -> const TensorInfo* {
    const TensorInfo* t = g.find(name);
    if (!t) fail("missing required tensor '" + name + "'");
    return t;
  };
  auto check_role = [&](const std::string& name, bool required, auto&& check_fn) -> bool {
    const TensorInfo* t = required ? req(name) : g.find(name);
    if (!t) return !required;
    return check_fn(t);
  };

  if (n_layers <= 0) return fail("invalid layer count " + std::to_string(n_layers));
  const int64_t block_count = g.get_i64("deepseek41.block_count", -1);
  if (block_count != n_layers) {
    return fail("invalid deepseek41.block_count: expected " + std::to_string(n_layers) + ", got " +
                std::to_string(block_count));
  }
  const int64_t expert_count = g.get_i64("deepseek41.expert_count", -1);
  if (expert_count != cfg.n_experts) {
    return fail("invalid deepseek41.expert_count: expected " + std::to_string(cfg.n_experts) + ", got " +
                std::to_string(expert_count));
  }

  if (const TensorInfo* t = req("token_embd.weight"); !t) return false;
  else if (!arch::embed_supported((int)t->type)) {
    return fail("unsupported token_embd tensor type for '" + t->name + "': " + fmt_type(t->type) +
                " (supported: Q6_K, Q5_K, Q8_0, BF16, F16)");
  } else if (!check_shape2(t, cfg.dim, cfg.vocab)) {
    return false;
  }
  const TensorInfo* engram_t = g.find("per_layer_token_embd.weight");
  if (!engram_t && engram_g) engram_t = engram_g->find("per_layer_token_embd.weight");
  if (!engram_t) return fail("missing required tensor 'per_layer_token_embd.weight'");
  if (!arch::engram_row_supported((int)engram_t->type)) {
    return fail("unsupported engram tensor type for '" + engram_t->name + "': " + fmt_type(engram_t->type) +
                " (supported: IQ4_NL, Q4_K, Q3_K, Q2_K, Q5_K, Q6_K, Q8_0, BF16, F8_E4M3)");
  }
  if (engram_t->n_dims != 2 || engram_t->ne[0] != 256 || engram_t->ne[1] <= 0) {
    return fail("invalid engram tensor shape for '" + engram_t->name +
                "': expected 2D [256, N] with N > 0, got " + fmt_shape(engram_t));
  }
  if (!check_role("output.weight", true, check_linear_2d(cfg.dim, cfg.vocab))) return false;
  if (!check_role("output_norm.weight", true, check_f32_1d(cfg.dim))) return false;

  struct Shape2Spec { const char* name; int64_t d0, d1; };
  struct Shape1Spec { const char* name; int64_t d0; };
  static constexpr Shape2Spec kReqLinear2D[] = {
      {"attn_q_a.weight", 5120, 1280},
      {"attn_q_b.weight", 1280, 32768},
      {"attn_kv.weight", 5120, 512},
      {"attn_output_b.weight", 8192, 5120},
  };
  static constexpr Shape1Spec kReqF32_1D[] = {
      {"attn_norm.weight", 5120},      {"ffn_norm.weight", 5120},
      {"attn_q_a_norm.weight", 1280},  {"attn_kv_a_norm.weight", 512},
      {"attn_sinks.weight", 64},       {"hc_attn_scale.weight", 3},
      {"hc_attn_base.weight", 24},     {"hc_ffn_scale.weight", 3},
      {"hc_ffn_base.weight", 24},
  };
  static constexpr Shape2Spec kReqF32_2D[] = {
      {"hc_attn_fn.weight", 20480, 24},
      {"hc_ffn_fn.weight", 20480, 24},
  };

  for (int l = 0; l < n_layers; l++) {
    for (const auto& s : kReqLinear2D) {
      if (!check_role(ln(l, s.name), true, check_linear_2d(s.d0, s.d1))) return false;
    }
    if (!check_role(ln(l, "attn_output_a.weight"), true, check_attn_output_a)) return false;
    for (const auto& s : kReqF32_1D) {
      if (!check_role(ln(l, s.name), true, check_f32_1d(s.d0))) return false;
    }
    for (const auto& s : kReqF32_2D) {
      if (!check_role(ln(l, s.name), true, check_f32_2d(s.d0, s.d1))) return false;
    }
    if (!check_role(ln(l, "ffn_gate_inp.weight"), true, check_router)) return false;
    if (!check_role(ln(l, "exp_probs_b.bias"), true, check_bias)) return false;
    if (!check_role(ln(l, "exp_probs_b_vl.bias"), false, check_bias)) return false;

    const bool kvsrc = cfg.is_kv_source(l);
    const bool idxsrc = cfg.is_index_source(l);
    const bool engram = cfg.is_engram(l);
    // Compressor gate is only used (and present in GGUFs) on ratio>1 KV-source layers; layer 20 has ratio 1.
    const bool cgate_req = kvsrc && l < (int)cfg.compress_ratio.size() && cfg.compress_ratio[l] > 1;

    if (!check_role(ln(l, "attn_compressor_kv.weight"), kvsrc, check_linear_2d(5120, 512))) return false;
    if (!check_role(ln(l, "attn_compressor_gate.weight"), cgate_req, check_linear_2d(5120, 512))) return false;
    if (!check_role(ln(l, "attn_compressor_norm.weight"), kvsrc, check_f32_1d(512))) return false;
    if (!check_role(ln(l, "indexer.attn_k.weight"), kvsrc, check_idx_k)) return false;
    if (!check_role(ln(l, "indexer.k_norm.weight"), kvsrc, check_f32_1d(128))) return false;
    if (!check_role(ln(l, "indexer.attn_q_b.weight"), idxsrc, check_linear_2d(1280, 4096))) return false;
    if (!check_role(ln(l, "indexer.proj.weight"), idxsrc, check_linear_2d(5120, 32))) return false;
    if (!check_role(ln(l, "engram_kv.weight"), engram, check_linear_2d(6144, 25600))) return false;
    if (!check_role(ln(l, "engram_gate.weight"), engram, check_f32_2d(5120, 4))) return false;

    const TensorInfo* sg = req(ln(l, "ffn_gate_shexp.weight"));
    const TensorInfo* su = sg ? req(ln(l, "ffn_up_shexp.weight")) : nullptr;
    const TensorInfo* sd = su ? req(ln(l, "ffn_down_shexp.weight")) : nullptr;
    if (!sg || !su || !sd) return false;
    for (const TensorInfo* t : {sg, su, sd}) {
      if (!q::moe_shared_supported((QType)(int)t->type)) {
        return fail("unsupported shared-expert tensor type for '" + t->name + "': " + fmt_type(t->type));
      }
    }
    if (su->type != sg->type) {
      return fail("shared-expert type mismatch on layer " + std::to_string(l) + ": '" + sg->name + "' is " +
                  fmt_type(sg->type) + " but '" + su->name + "' is " + fmt_type(su->type));
    }
    if (sd->type != sg->type) {
      return fail("shared-expert type mismatch on layer " + std::to_string(l) + ": '" + sg->name + "' is " +
                  fmt_type(sg->type) + " but '" + sd->name + "' is " + fmt_type(sd->type));
    }
    if (!check_shape2(sg, 5120, 2304) || !check_shape2(su, 5120, 2304) || !check_shape2(sd, 2304, 5120)) return false;

    const TensorInfo* rg = req(ln(l, "ffn_gate_exps.weight"));
    const TensorInfo* ru = rg ? req(ln(l, "ffn_up_exps.weight")) : nullptr;
    const TensorInfo* rd = ru ? req(ln(l, "ffn_down_exps.weight")) : nullptr;
    if (!rg || !ru || !rd) return false;
    for (const TensorInfo* t : {rg, ru, rd}) {
      if (!q::moe_routed_supported((QType)(int)t->type)) {
        return fail("unsupported routed-expert tensor type for '" + t->name + "': " + fmt_type(t->type));
      }
    }
    if (ru->type != rg->type) {
      return fail("routed-expert gate/up type mismatch on layer " + std::to_string(l) + ": '" + rg->name + "' is " +
                  fmt_type(rg->type) + " but '" + ru->name + "' is " + fmt_type(ru->type));
    }
    if (!check_shape3(rg, 5120, 2304, cfg.n_experts) || !check_shape3(ru, 5120, 2304, cfg.n_experts) ||
        !check_shape3(rd, 2304, 5120, cfg.n_experts)) {
      return false;
    }
  }
  return true;
}

}  // namespace ms::ds41
