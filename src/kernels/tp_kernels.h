#pragma once
// the tensor-parallel kernels' variant names (src/kernels/tp.cl; the tensor-parallel CMake block builds exactly
// these) - kernels.h's rule: every define a binary bakes is in its name, so a host / device disagreement is a missing
// file at capture.
#include <string>

#include "kernels/kernels.h"

namespace kernels {

// The Control word index of the winner's value (runtime::Control::out_value); CTRL_OUTV in the CMake block.
inline constexpr unsigned kCtrlOutValue = 20;
// Rows the crossing's landing and counters are laid out for (tp.cl TP_MROWS): DecodeScratchDims::kM; the row steps
// of 16 and 32 rows across requests cross on their own landing laid out for kTpWideMRows.
inline constexpr unsigned kTpMRows = 8;
inline constexpr unsigned kTpWideMRows = 32;

// tp_send + tp_res_fold for card `rank`: M rows of `hidden`, FOLD_G work-groups, `s_loc` local split-K slices, the
// slices or the folded form; `mrows` the landing's rows (`_MR<mrows>` when not kTpMRows).
// `wire_bf16`: tp.cl's TP_WIRE_BF16 (both parts rounded to bf16 on the wire and in the fold), `_BF16`.
inline std::string tp_cross_variant(unsigned M, unsigned hidden, unsigned fold_g, unsigned s_loc, bool folded,
                                    unsigned rank, unsigned mrows = kTpMRows, bool wire_bf16 = false) {
  return "tp_cross_M" + std::to_string(M) + "_K" + std::to_string(hidden) + "_G" + std::to_string(fold_g) + "_S" +
         std::to_string(s_loc) + (folded ? "_F" : "_X") + "_R" + std::to_string(rank) +
         (mrows == kTpMRows ? std::string() : "_MR" + std::to_string(mrows)) + (wire_bf16 ? "_BF16" : "");
}
// The split-K S a tp card's gate||up (its shape's `s`) is looked up and bound at in a list of M rows: 1 at the 32-row
// step (its kSmallMTuning row in the 2x8 work-group, the SiLU's _S1 build), else the shape's; the shape's at every M
// under --deterministic (`one_form`: the 32-row step's rows then sum as every other list's).
inline unsigned tp_gate_up_s(unsigned M, unsigned s, bool one_form = false) {
  return M == kTpWideMRows && !one_form ? 1 : s;
}
// a row-parallel linear of the folded crossing with tp_send as its tail (gemv.cl / gemm_sm.cl TP_FOLD_SEND,
// tp_fold_send.h): its gemv / gemm_sm variant name + this suffix, arguments (w, scales, x, out, peer_land, send_ctr,
// own). Its arrival counters follow the send's call counters: tp::Layout::fold_g words more in send_ctr (TP_FOLD_G is
// the layout's fold_g, 20).
inline std::string tp_fold_send_variant(const std::string& linear, bool gemm_sm) {
  return linear + (gemm_sm ? "_tf" : "_TF");
}

// tp_argmax_stage1 / _stage2 over a card's `rows` logits, `used` of them real, its first id `base`.
inline std::string tp_argmax_variant(unsigned M, unsigned rows, unsigned used, unsigned base) {
  return "tp_argmax_M" + std::to_string(M) + "_N" + std::to_string(rows) + "_U" + std::to_string(used) + "_B" +
         std::to_string(base);
}

}  // namespace kernels
