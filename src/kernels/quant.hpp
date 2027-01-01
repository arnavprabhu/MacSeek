#pragma once
// Quantized matrix kernels (quant module): host-side encode functions. See docs/modules/quant.md.
// All functions only encode into the given Enc (never commit/wait). Weights are raw GGUF block rows: a [in -> out]
// matrix is `rows = out` rows of `cols = in` elements. Activations/outputs are F32 unless documented otherwise.
#include <string>
#include "core/metal.hpp"
#include "kernels/quant_types.hpp"

namespace ms::q {

// Launch shape for the matvec family: nr rows per simdgroup, rsg row-simdgroups per threadgroup, ks simdgroups
// splitting K inside a threadgroup (threadgroup = rsg*ks simdgroups). 0 = auto (tuned table, see quant.mm).
struct MvCfg { int nr = 0, rsg = 0, ks = 0; };

bool matvec_supported(QType t);
bool matvec_exact_supported(QType t);
bool matmul_supported(QType t);
bool moe_routed_supported(QType t);
bool moe_shared_supported(QType t);

namespace detail {
const char* kname(QType t);
const char* moe_routed_name(QType t);
const char* moe_shared_name(QType t);
const char* mm_moe_name(QType t);
int gpu_qk(QType t);
int gpu_lpb(QType t);
bool mxfp4_opt_env();
MvCfg matvec_auto_cfg(QType t, int rows, int cols, bool mxfp4_opt);
MvCfg apply_matvec_cfg_overrides(MvCfg base, MvCfg explicit_cfg, MvCfg env_cfg);
}  // namespace detail

// Launch shape encode_matvec would use for this matrix (auto table + MACSEEK_MV_* overrides): splitting a matrix into
// row chunks that all use this shape (chunk rows a multiple of nr*rsg) gives bit-identical rows.
MvCfg matvec_cfg(QType t, int rows, int cols);

// Decode matvec with the input RMSNorm fused into the x loads: y = W . (x * rsqrt(mean(x^2) + eps) * norm_w), x has
// `cols` elements. Bit-identical to arch::encode_rmsnorm(x, norm_w, tmp, 1, cols, eps) -> barrier -> encode_matvec(tmp)
// for cols > 1024 (the RMSNorm reduction is replayed exactly); types F32 F16 BF16 Q8_0 Q5_K Q6_K.
// tiles_per_tg: row tiles (nr*rsg rows) per threadgroup, amortizing the norm prologue (0 = MACSEEK_MV_RN_TPT, default 8).
void encode_matvec_rmsnorm(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& x, const Buffer& norm_w,
                           float eps, const Buffer& y, int tiles_per_tg = 0);

// y[rows] (+)= W[rows x cols] . x[cols]. groups > 1: block-diagonal, rows split into `groups` equal row groups and
// group g reads x[g*cols .. g*cols+cols) (attn_output_a: groups=8, cols=4096, rows=8192, x has 32768 elements).
void encode_matvec(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& x, const Buffer& y,
                   bool accumulate = false, int groups = 1, MvCfg cfg = {});

// Y[n x rows] (+)= X[n x cols] . W^T for n in 1..16 (one weight read serves all n columns). X row stride = cols
// (or groups*cols for block-diagonal), Y row stride = rows.
void encode_matvec_n(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& X, const Buffer& Y, int n,
                     bool accumulate = false, int groups = 1);

// Exact multi-token decode matvec (n in 1..8): bit-identical to n sequential encode_matvec calls (same Q::dot & ks
// reduction order), reading quantized weight blocks once into L1 across all n tokens. Types: F32 F16 BF16 Q8_0 Q5_K Q6_K.
void encode_matvec_exact_n(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& X, const Buffer& Y, int n,
                           bool accumulate = false, int groups = 1);

// Prefill: Y[n x rows] (+)= X[n x cols] . W^T for n >= 32 (any n works). Weight tiles are dequantized to half in
// threadgroup memory and multiplied with the Metal 4 tensor API (MPP matmul2d, F32 accumulate). The tensor units need
// half activations: encode_matmul converts X into an internal module-owned scratch (barrier before + after);
// when one X feeds several matmuls, convert once with encode_f32_to_f16 and call encode_matmul_h.
void encode_matmul(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& X, const Buffer& Y, int n,
                   bool accumulate = false);
void encode_f32_to_f16(Enc& e, const Buffer& X, const Buffer& X16, size_t count);  // count % 4 == 0
// X16: half[n x x_stride] (x_stride = cols if 0), Y: F32 or F16 [n x y_stride] (y_stride = rows if 0)
void encode_matmul_h(Enc& e, QType t, const Buffer& W, int rows, int cols, const Buffer& X16, const Buffer& Y, int n,
                     bool accumulate = false, int x_stride = 0, int y_stride = 0, bool y_f16 = false);

// Descriptor for one matmul inside encode_matmul_h_batch (all items share token count `n`).
struct MatmulHItem {
  QType t;
  Buffer W;
  int rows, cols;
  Buffer X16, Y;
  bool accumulate = false;
  int x_stride = 0;
  int y_stride = 0;
  bool y_f16 = false;
};
// Batched encode_matmul_h for independent matmuls sharing `n`: non-predeq items dispatch directly without barriers;
// predeq items share disjoint 256-byte aligned slices of deq_scratch behind a single barrier pair (split into
// consecutive sub-batches if the combined FP16 footprint exceeds the 1 GiB scratch cap).
void encode_matmul_h_batch(Enc& e, const MatmulHItem* items, int count, int n);

// ---- MoE ----
constexpr int kExpertDim = 5120, kExpertInter = 2304, kMaxRouted = 6;

// One routed expert slot: three contiguous raw-block byte ranges (gate [5120->2304], up [5120->2304],
// down [2304->5120]), each an ms::Buffer (buf + byte offset) -- may live in the same arena buffer.
struct ExpertSlot { Buffer gate, up, down; };

struct MoeDecodeArgs {
  QType t_gate_up = QType::IQ1_S;   // routed gate/up type (IQ1_S or IQ2_XXS)
  QType t_down = QType::IQ1_S;      // routed down type (IQ1_S or IQ2_XXS)
  int n_routed = 6;                 // 0..6
  ExpertSlot slot[kMaxRouted];
  Buffer weights;                   // F32[n_routed] routing weights (device buffer, may be GPU-written)
  bool has_shared = true;
  QType t_shared = QType::Q6_K;     // shared expert type (Q6_K or Q8_0), weight 1
  ExpertSlot shared;
  Buffer x;                         // F32[5120] (normed FFN input)
  Buffer y;                         // F32[5120], result is ACCUMULATED into y
  Buffer scratch;                   // >= moe_decode_scratch_bytes()
  // launch shape overrides of the table variants (0 = MACSEEK_MOE_* env / default). Rows per simdgroup (nr) and
  // row-simdgroups per threadgroup (rsg) do not change any row's summation order: results are bit-identical.
  int gu_nr = 0, gu_rsg = 0, d_nr = 0, d_rsg = 0;
  bool overwrite_shared = false;   // when true, SharedDown overwrites y instead of += (saves fill0 when shared runs first)
};
size_t moe_decode_scratch_bytes();
// Two dispatches (gate+up+swiglu for all experts incl. shared, then down for all experts accumulated into y) with a
// barrier between them. swiglu: u = clamp(up, -10, 10), g = min(gate, 10), h = silu(g) * u * weight.
void encode_moe_decode(Enc& e, const MoeDecodeArgs& a);
// Same, but routed expert matrices come from `table`: kMaxRouted entries of 3 device addresses {gate, up, down}
// (uint64, filled by the CPU before the GPU runs this). a.slot[] is ignored. The caller makes the arena resident.
void encode_moe_decode_table(Enc& e, const MoeDecodeArgs& a, const Buffer& table);
// Pieces of encode_moe_decode_table, so independent work can run while the CPU resolves the routed experts
// (decode handshake overlap, MACSEEK_DEC_SYNC):
//   SharedGu then AfterSharedGu  == All, bit-identical (each h element is computed by the same thread code)
//   Shared then Routed           == All up to float summation order (y += shared; y += routed instead of one sum)
//   SharedGu then SharedDown     == Shared, bit-identical (the shared expert's gate/up and its down projection alone)
// SharedGu / Shared / SharedDown never read `table`.
enum class MoePart { All, SharedGu, AfterSharedGu, Shared, Routed, SharedDown, RoutedGu, RoutedDown };
void encode_moe_decode_table_part(Enc& e, const MoeDecodeArgs& a, const Buffer& table, MoePart part);

// Exact multi-token MoE verify (n in 1..8, bit-identical to n sequential decode calls).
// UniqueGu descriptor filled by CPU per layer after routing (56 bytes, matches quant_moe.metal QDecUniqueGu).
struct UniqueGuDesc {
  uint64_t g, u;
  uint32_t n_uses;
  uint32_t tk[8];   // (t << 4) | k
  uint32_t pad;
};
size_t moe_verify_scratch_bytes(int max_n);   // float[(max_n * 6 + max_n) * kExpertInter]
// Shared expert for n tokens: 1x DRAM weight read, bit-identical to n calls of SharedGu/SharedDown.
// h_s is at scratch + max_n_routed_offset (specifically scratch + n * 6 * kExpertInter * 4).
void encode_moe_verify_shared(Enc& e, const MoeDecodeArgs& a, int n, bool do_gu, bool do_down);
// Portable selection helpers for verify routed gate+up uM/uM8 kernel dispatch (MACSEEK_MOE_GU_UM8, opt-in default off).
// When enabled for n >= 5, experts with nu 2..4 stay on the MT=4 tile (q_moe_gu_t_r_uM) and only experts with
// nu 5..8 use the single-pass 8-token tile (q_moe_gu_t_r_uM8).
bool moe_gu_um8_from_env(bool dflt = false);
bool moe_verify_use_um8(int n, bool um8_enabled);
bool moe_verify_use_um8_tile(int n, uint32_t nu, bool um8_enabled);
std::string moe_verify_um_kernel_name(QType t, bool mt8);

// Routed experts for n tokens: deduplicated gate/up via uniq_table[6*n] (entries with n_uses==0 skipped) +
// 2D-grid down via ptr_table[n*6] ({g,u,d} per (t,k)). Bit-identical to n calls of Routed.
// part: 0 = gate+up + barrier + down (default), 1 = gate+up only, 2 = down only (for two-phase I/O overlap).
void encode_moe_verify_routed(Enc& e, const MoeDecodeArgs& a, const Buffer& uniq_table, const Buffer& ptr_table, int n,
                              int part = 0, const Buffer& ind_buf = Buffer{});

// Prefill MoE (grouped GEMM over experts, tensor API). Routing is given in expert-sorted order: routed expert j
// (0..n_exp-1, any subset of the layer's experts) owns entries [offs[j], offs[j+1]) of tok[] (token row in X) and
// wt[] (routing weight). slot_of[t*k_per_token + k] = entry index of token t's k-th routed expert (-1 = none); the
// final reduction sums Y[t] += shared(t) + sum_k Z[slot_of[t][k]] in that fixed order (deterministic).
// Scratch layout (caller-owned, shared storage; must not be in use by an in-flight command buffer because the host
// writes the expert pointer / tile tables into its header at encode time):
//   header | Xg half[(total+n) x 5120] | H half[(total+n) x 2304] | Z f32[(total+n) x 5120] | W16 half[3 x 2304 x 5120]
// (W16: the shared expert's gate|up|down dequantized to half for the dense GEMMs, 67.5 MiB)
struct MoePrefillArgs {
  QType t_gate_up = QType::IQ1_S, t_down = QType::IQ1_S;
  int n_tokens = 0;                   // rows of X / Y
  int n_exp = 0;                      // routed experts with >= 1 token
  const ExpertSlot* slots = nullptr;  // host [n_exp]
  const int* offs = nullptr;          // host [n_exp + 1], offs[0] = 0, offs[n_exp] = total
  Buffer tok;                         // device int32[total]
  Buffer wt;                          // device F32[total]
  Buffer slot_of;                     // device int32[n_tokens * k_per_token]
  int k_per_token = 6;
  bool has_shared = true;
  QType t_shared = QType::Q6_K;
  ExpertSlot shared;
  Buffer X;                           // F32[n_tokens x 5120] (or F16[n_tokens x 5120] when x_f16=true)
  Buffer Y;                           // F32[n_tokens x 5120], ACCUMULATED
  Buffer scratch;                     // >= moe_prefill_scratch_bytes(total, n_tokens, n_exp)
  // kernel selection (-1 = env / default): path 1 = per-simdgroup register-dequant kernels (MACSEEK_MOEP_PATH, default;
  // falls back to path 0 automatically if the GPU's cooperative-tensor layout differs from q_coop_deq),
  // 0 = threadgroup dequant-tile kernels (previous implementation); shared_dense 1 = shared expert through half
  // pre-dequantization + dense GEMMs (MACSEEK_MOEP_SHDENSE, default), 0 = through the grouped kernels
  int path = -1;
  int shared_dense = -1;
  bool overwrite = false;             // true: q_moe_reduce writes *y = s (and 0 for empty tokens) instead of *y += s
  bool x_f16 = false;                 // true: X is F16[n_tokens x 5120] (dispatch q_moe_gather_f16)
};
size_t moe_prefill_scratch_bytes(int total_entries, int n_tokens, int n_exp = 384);
// Pure path-selection policy for MoE prefill (shared with CPU unit tests):
//   requested_path: MoePrefillArgs::path (-1 = use env_path, 0 = TG-memory, 1 = register dequant)
//   env_path:       MACSEEK_MOEP_PATH (default 1)
//   layout_check:   MACSEEK_MOEP_LAYOUT_CHECK != 0 (default true)
//   probe_mismatches: invoked lazily only when effective path == 1 and layout_check is true;
//                     returns 0 iff the GPU cooperative-tensor layout matches q_coop_deq.
template <class ProbeFn>
inline int select_moe_prefill_path(int requested_path, int env_path, bool layout_check, ProbeFn&& probe_mismatches) {
  int path = requested_path >= 0 ? requested_path : env_path;
  if (path == 1 && layout_check && probe_mismatches() != 0) path = 0;
  return path;
}
// Runs a one-time GPU probe (outside any caller Enc, gated by MACSEEK_MOEP_LAYOUT_CHECK, default 1) to check whether
// the GPU's cooperative-tensor layout matches q_coop_deq. Returns false when MACSEEK_MOEP_PATH != 1 or the layout
// differs (encode_moe_prefill falls back to path 0).
bool moe_prefill_layout_ok();
// Batched startup layout-probe handle for q_moe_layout_check (MACSEEK_BATCH_LAYOUT_PROBES=1).
// encode_moe_prefill_layout_probe() encodes q_moe_layout_check into `e` without waiting; after caller calls
// e.wait(), finish_moe_prefill_layout_probe() reads back and caches the result and releases temporary buffers.
struct MoeLayoutProbe {
  Buffer x, z, r;
  bool active = false;
};
MoeLayoutProbe encode_moe_prefill_layout_probe(Enc& e);
void finish_moe_prefill_layout_probe(MoeLayoutProbe& probe);
void encode_moe_prefill(Enc& e, const MoePrefillArgs& a);

}  // namespace ms::q
