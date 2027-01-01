// Portable CPU-side quantization capability predicates and shared kernel-name lookup helpers.
#include "kernels/quant.hpp"
#include <algorithm>
#include "core/env.hpp"

namespace ms::q {

namespace detail {

const char* kname(QType t) {
  switch (t) {
    case QType::F32: return "f32"; case QType::F16: return "f16"; case QType::BF16: return "bf16";
    case QType::Q4_0: return "q4_0"; case QType::Q8_0: return "q8_0";
    case QType::Q2_K: return "q2_k"; case QType::Q3_K: return "q3_k"; case QType::Q4_K: return "q4_k";
    case QType::Q5_K: return "q5_k"; case QType::Q6_K: return "q6_k";
    case QType::IQ1_S: return "iq1_s"; case QType::IQ1_M: return "iq1_m";
    case QType::IQ2_XXS: return "iq2_xxs"; case QType::IQ2_XS: return "iq2_xs"; case QType::IQ2_S: return "iq2_s";
    case QType::IQ3_XXS: return "iq3_xxs"; case QType::IQ3_S: return "iq3_s";
    case QType::MXFP4: return "mxfp4"; case QType::Q1_0: return "q1_0";
    default: return nullptr;
  }
}

const char* moe_routed_name(QType r) {
  switch (r) {
    case QType::IQ1_S: return "iq1_s";
    case QType::IQ1_M: return "iq1_m";
    case QType::IQ2_XXS: return "iq2_xxs";
    case QType::IQ2_XS: return "iq2_xs";
    case QType::IQ2_S: return "iq2_s";
    case QType::IQ3_XXS: return "iq3_xxs";
    case QType::IQ3_S: return "iq3_s";
    case QType::Q2_K: return "q2_k";
    case QType::Q3_K: return "q3_k";
    case QType::Q4_K: return "q4_k";
    case QType::MXFP4: return "mxfp4";
    case QType::Q1_0: return "q1_0";
    default: return nullptr;
  }
}

const char* moe_shared_name(QType s) {
  switch (s) {
    case QType::Q5_K: return "q5_k";
    case QType::Q6_K: return "q6_k";
    case QType::Q8_0: return "q8_0";
    case QType::BF16: return "bf16";
    default: return nullptr;
  }
}

const char* mm_moe_name(QType t) {
  switch (t) {
    case QType::IQ1_S: return "iq1_s"; case QType::IQ1_M: return "iq1_m";
    case QType::IQ2_XXS: return "iq2_xxs"; case QType::IQ2_XS: return "iq2_xs"; case QType::IQ2_S: return "iq2_s";
    case QType::IQ3_XXS: return "iq3_xxs"; case QType::IQ3_S: return "iq3_s";
    case QType::Q2_K: return "q2_k"; case QType::Q3_K: return "q3_k"; case QType::Q4_K: return "q4_k";
    case QType::Q5_K: return "q5_k"; case QType::Q6_K: return "q6_k"; case QType::Q8_0: return "q8_0";
    case QType::BF16: return "bf16"; case QType::MXFP4: return "mxfp4"; case QType::Q1_0: return "q1_0";
    default: return nullptr;
  }
}

int gpu_qk(QType t) { return block_elems(t) == 1 ? 256 : block_elems(t); }

int gpu_lpb(QType t) {
  switch (t) {
    case QType::F32: case QType::F16: case QType::BF16: return 32;
    case QType::Q4_0: case QType::Q8_0: case QType::MXFP4: case QType::Q1_0: return 4;
    case QType::IQ2_S: case QType::IQ3_XXS: case QType::IQ3_S: return 8;
    default: return 16;
  }
}

bool mxfp4_opt_env() { return env_int("MACSEEK_MXFP4_OPT", 0) != 0; }

MvCfg matvec_auto_cfg(QType t, int rows, int cols, bool mxfp4_opt) {
  MvCfg c;
  const int bpi = 32 / gpu_lpb(t);
  const int iters = (cols / gpu_qk(t) + bpi - 1) / bpi;
  if (t == QType::IQ2_S || t == QType::IQ3_XXS || t == QType::IQ3_S) {
    c.nr = rows >= 8192 ? 4 : rows >= 1024 ? 2 : 1; c.ks = 1; c.rsg = 2;
    return c;
  }
  if (t == QType::Q1_0) {
    c.nr = rows >= 1024 ? 4 : 1; c.ks = 1; c.rsg = rows >= 8192 ? 2 : 1;
    return c;
  }
  if (t == QType::MXFP4 && mxfp4_opt) {
    c.nr = rows >= 1024 ? 4 : 1; c.ks = 1; c.rsg = rows >= 8192 ? 2 : 1;
    return c;
  }
  if (t == QType::IQ1_S || t == QType::IQ1_M || t == QType::IQ2_XXS || t == QType::IQ2_XS) {  // ALU-bound decode
    c.nr = rows >= 1024 ? 4 : 1; c.ks = iters >= 8 ? 2 : 1; c.rsg = 2;
    return c;
  }
  if (t == QType::Q5_K || t == QType::Q4_K) {  // higher register pressure: fewer rows/sg keeps occupancy high (bench_qmatvec --sweep)
    if (cols <= 1536 && rows >= 8192) { c.nr = 2; c.rsg = 2; c.ks = 1; return c; }
    c.nr = 1;
    if (rows >= 65536 || (cols <= 2560 && rows >= 4096)) { c.ks = 1; c.rsg = 4; return c; }
    c.ks = iters >= 8 ? 4 : (iters >= 4 ? 2 : 1);
    c.rsg = std::max(1, 4 / c.ks);
    return c;
  }
  c.nr = rows >= 8192 ? 4 : rows >= 2048 ? 2 : 1;
  c.ks = 1;
  while (c.ks < 32 && c.ks * 2 <= iters && (c.ks < 8 || (long)rows / c.nr * c.ks < 4096)) c.ks *= 2;
  c.rsg = std::max(1, 8 / c.ks);
  return c;
}

MvCfg apply_matvec_cfg_overrides(MvCfg base, MvCfg explicit_cfg, MvCfg env_cfg) {
  if (explicit_cfg.nr) base.nr = explicit_cfg.nr;
  if (explicit_cfg.rsg) base.rsg = explicit_cfg.rsg;
  if (explicit_cfg.ks) base.ks = explicit_cfg.ks;
  if (env_cfg.nr) base.nr = env_cfg.nr;
  if (env_cfg.rsg) base.rsg = env_cfg.rsg;
  if (env_cfg.ks) base.ks = env_cfg.ks;
  return base;
}

}  // namespace detail

bool matvec_supported(QType t) { return detail::kname(t) != nullptr; }

bool matvec_exact_supported(QType t) {
  switch (t) {
    case QType::F32: case QType::F16: case QType::BF16: case QType::Q8_0:
    case QType::Q2_K: case QType::Q3_K: case QType::Q4_K: case QType::Q5_K: case QType::Q6_K:
    case QType::MXFP4: return true;
    default: return false;
  }
}

bool matmul_supported(QType t) { return detail::kname(t) != nullptr && t != QType::Q4_0; }

bool moe_routed_supported(QType t) { return detail::moe_routed_name(t) != nullptr && detail::mm_moe_name(t) != nullptr; }

bool moe_shared_supported(QType t) { return detail::moe_shared_name(t) != nullptr && detail::mm_moe_name(t) != nullptr; }

}  // namespace ms::q
