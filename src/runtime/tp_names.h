#pragma once
// Every kernel Qwen3.8's tensor-parallel lists bind, by name, from the shapes a card's lists are captured at
// (model::tp_card_desc, the MTP head at model::qwen38()'s): one place for what runtime/capture.cc's TP walks and the
// prompt pass (runtime/prefill/tp_prefill.cc) load. capture.cc binds a TP list's kernels only from tp_decode_names();
// tests/kernels/qwen38_tp_names_test.cc holds both sets to the binaries the tp kernel table builds.
#include <cstdint>
#include <set>
#include <string>

#include "runtime/verify_attn.h"

namespace runtime {

// The most sequences a tensor-parallel row draft list drafts for at once: every request of a pair's eight (the MTP
// head's row binaries at M = 2..8).
inline constexpr uint32_t kTpDraftRows = 8;
// The row lists' attention: key blocks a run (BatchRowsBind::attn_blocks) - the pool's one form's (kPoolAttnBlocks),
// as one card's runtime::Engine::kRowsAttnBlocks.
inline constexpr uint32_t kTpRowsAttnBlocks = kPoolAttnBlocks;

// The union over every list a TpEngine captures on either card: the decode list (both crossings), the MTP verify lists
// at M = 1..MtpBuffers::kSlots, the draft lists (with and without the draft probability) and the tap verify lists at
// M = 1..TapVerifyDims::kSlots, bf16 and int8 KV, each verify width's attention as v2 and as DPAS where it is built;
// and with sequence slots every slot's own lists over its KV pages, the row lists at M = 2..DecodeScratchDims::kM, 16
// and 32 with the head's KV fill (and the flush of a sequence's pending delta-net rows), and the row draft lists at
// M = 2..kTpDraftRows. `mrope`: a vision tower is loaded (loader::LoadedModel::mrope), so the target's KV writers are
// their M-RoPE builds (`_MR`); without one every name is a plain build.
const std::set<std::string>& tp_decode_names(bool mrope);

// The prompt pass's kernels at the card's heads and shapes (step_tp_unit's units on both backends, the tp fold, the
// head's KV, the card's head and argmax), bf16 and int8 KV. The shared pf_gemm forms the linears tile with carry no
// shape and are not listed. `mrope` as tp_decode_names': the target's writers' `_MR` builds.
const std::set<std::string>& tp_prefill_names(bool mrope);

}  // namespace runtime
