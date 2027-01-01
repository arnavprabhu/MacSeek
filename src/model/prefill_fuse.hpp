#pragma once
// Runtime switches for chunked-prefill (n > mvn_max) kernel fusions.
// Master switch MACSEEK_PF_FUSE defaults to 1 (verified bit-exact on Apple Silicon Metal 4; set 0 to roll back).
// Individual stage flags override the master switch when set and non-empty.
#include "core/env.hpp"

namespace ms {

struct PrefillFuseOpts {
  bool woa = true;             // MACSEEK_PF_FUSE_WOA: strided FP16 wo_a -> oa_use, skip P.otmp / m_ungroup / L.o_b f32->f16
  bool hc_norm = true;         // MACSEEK_PF_FUSE_HC_NORM: FP16 output from arch_hc_post_pre_n & q_a_norm arch_rmsnorm
  bool router = true;          // MACSEEK_PF_FUSE_ROUTER: single FP16 conversion of P.x shared by L.gate_inp & L[l+1].gate_inp
  bool moe_overwrite = true;   // MACSEEK_PF_FUSE_MOE_OVERWRITE: overwrite=1 on MoE group 0, skip fill(P.sub)
  bool attn_f16 = false;       // MACSEEK_PF_FUSE_ATTN_F16: direct FP16 output from attn_pf2_pv* into P.aout (default 0 until Metal verified)
  bool ffn_f16 = false;        // MACSEEK_PF_FUSE_FFN_F16: direct FP16 output from hc_ffn into P.x for router & q_moe_gather_f16 (default 0 until Metal verified)

  static PrefillFuseOpts from_env() {
    const long master = env_int("MACSEEK_PF_FUSE", 1) != 0 ? 1 : 0;
    PrefillFuseOpts o;
    o.woa = env_int("MACSEEK_PF_FUSE_WOA", master) != 0;
    o.hc_norm = env_int("MACSEEK_PF_FUSE_HC_NORM", master) != 0;
    o.router = env_int("MACSEEK_PF_FUSE_ROUTER", master) != 0;
    o.moe_overwrite = env_int("MACSEEK_PF_FUSE_MOE_OVERWRITE", master) != 0;
    o.attn_f16 = env_int("MACSEEK_PF_FUSE_ATTN_F16", 0) != 0;
    o.ffn_f16 = env_int("MACSEEK_PF_FUSE_FFN_F16", 0) != 0;
    return o;
  }
};

// Guard predicates shared between src/model/ds41.mm and CPU unit tests.
inline bool use_direct_attn_f16(const PrefillFuseOpts& f, int n, int mvn_max, bool folded_active,
                                bool actq_out, bool dbg_pf_on) {
  return f.attn_f16 && f.woa && n > mvn_max && folded_active && !actq_out && !dbg_pf_on;
}

inline bool use_direct_ffn_f16(const PrefillFuseOpts& f, bool dec, int n, int mvn_max,
                               bool dbg_pf, bool dbg_pf_on) {
  return f.ffn_f16 && f.router && !dec && n > mvn_max && !dbg_pf && !dbg_pf_on;
}

}  // namespace ms
