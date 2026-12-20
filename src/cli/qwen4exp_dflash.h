#pragma once
// --spec dflash beside a loaded Qwen3.8-Flash-Next (b70-serve, qwen4exp_dflash_seqs_test): the DFlash 2 drafter on the
// last card beside the output head - its weights (the target's embedding row 248077 is its mask row), the 2-bit copy
// of the int8 head its draft list pre-selects from, its buffers at max_len. Under tp the cards hold the head's
// vocabulary halves: card 1 gets the whole int8 head (both halves' rows and scales, the plan's tp_drafter_head_bytes)
// for the batched draft's rerank, and the drafter itself is built on card 0 (attach_split moves its selector to card 1;
// a request's own draft splits the candidates by the cards' halves).
// Several requests (desc.seqs > 1): the engine gives the drafter a session a request; attach() builds each request's
// lists over its own Controls.
#include <chrono>
#include <cstdint>
#include <memory>
#include <print>
#include <stdexcept>
#include <vector>

#include "kernels/dflash_kernels.h"   // the Flash-Next drafter's candidate count
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/dflash_loader.h"
#include "loader/lm_head_int8.h"
#include "loader/qwen4exp_loader.h"
#include "runtime/dflash/dflash_capture.h"
#include "runtime/dflash/dflash_drafter.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"

namespace cli::qwen4exp {

// The whole int8 head on `ctx`'s card from tp's two vocabulary halves (card 0's rows first; the copies over peer
// access): the heads' tiles are k-blocked (loader::int8_tiled_index - for each block of kInt8HeadKBlock 16-k steps
// every 16-row tile in row order), so each k-block is card 0's tiles then card 1's; the fp32 row scales concatenate.
inline std::unique_ptr<loader::DeviceWeight> whole_int8_head(l0::Context& ctx, const loader::DeviceWeight& h0,
                                                             const loader::DeviceWeight& h1) {
  const uint32_t K = h0.shape.K, N = h0.shape.N + h1.shape.N;
  const bool km = loader::int8_k_major(N);
  if (h0.kind != model::WeightKind::Int8 || h1.kind != model::WeightKind::Int8 || h1.shape.K != K ||
      loader::int8_k_major(h0.shape.N) != km || loader::int8_k_major(h1.shape.N) != km ||
      h0.mem.size() != size_t(K) * h0.shape.N || h1.mem.size() != size_t(K) * h1.shape.N)
    throw std::runtime_error("the drafter's head under --parallel tp: the two halves are not one head's int8 rows");
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  auto w = std::make_unique<loader::DeviceWeight>(loader::DeviceWeight{
      l0::Mem(ctx, l0::MemKind::Device, h0.mem.size() + h1.mem.size()),
      std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, h0.scales->size() + h1.scales->size()), h0.shape,
      model::WeightKind::Int8});
  w->shape.N = N;
  const uint32_t blocks = km ? K / 16 / loader::kInt8HeadKBlock : 1;
  const size_t s0 = h0.mem.size() / blocks, s1 = h1.mem.size() / blocks;   // a k-block of each half's tiles
  auto* dst = static_cast<uint8_t*>(w->mem.ptr());
  for (uint32_t b = 0; b < blocks; ++b) {
    imm.copy(dst + b * (s0 + s1), static_cast<const uint8_t*>(h0.mem.ptr()) + b * s0, s0);
    imm.copy(dst + b * (s0 + s1) + s0, static_cast<const uint8_t*>(h1.mem.ptr()) + b * s1, s1);
  }
  imm.copy(w->scales->ptr(), h0.scales->ptr(), h0.scales->size());
  imm.copy(static_cast<uint8_t*>(w->scales->ptr()) + h0.scales->size(), h1.scales->ptr(), h1.scales->size());
  return w;
}

struct Q4Drafter {
  // the card the drafter's weights load on: the last (tp: card 0, beside its layers)
  static l0::Context& card(const std::vector<l0::Context*>& ctx, bool tp) { return tp ? *ctx.front() : *ctx.back(); }
  // `w`: the drafter's weights, loaded on card(ctx, tp). Beside several requests of the batched draft (rows_drafter)
  // the scratch takes its widest pass (dflash::seqs_rows: the int4 drafter's four blocks, past four requests eight on
  // one card and tp alike: the one pass over both groups).
  Q4Drafter(const std::vector<l0::Context*>& ctx, const loader::Q4LoadedModel& m, bool tp, loader::DFlashWeights w,
            uint32_t max_len, uint32_t max_k)
      : head(tp ? whole_int8_head(*ctx.back(), *m.parts[0].lm_head, *m.parts[1].lm_head) : nullptr),
        d(card(ctx, tp), with_candidates(card(ctx, tp), std::move(w), head ? *head : *m.parts.back().lm_head),
          m.desc.vocab, max_len, max_k, rows_drafter(m.desc) ? m.desc.seqs : 1, true) {}

  // its draft list over the target's embedding (tp: in host RAM) and the int8 head (tp: card 1's whole copy)
  runtime::dflash::DFlashTarget target(const loader::Q4LoadedModel& m) const {
    runtime::dflash::DFlashTarget t;
    t.embed = m.parts[0].embed.get();
    t.head = head ? head.get() : m.parts.back().lm_head.get();
    t.vocab_rows = m.desc.vocab;
    t.vocab_used = m.desc.vocab_used;
    return t;
  }
  // one card: each request's draft list over its Control, and their batched draft
  void attach(runtime::qwen4exp::Qwen4ExpEngine& e, const std::vector<l0::Context*>& ctx, uint32_t max_len) {
    e.select(0);
    d.attach_target(*ctx.back(), target(e.model()), e.control_block(), max_len);
    if (e.seqs() > 1) {
      std::vector<const l0::Mem*> more;
      for (uint32_t r = 1; r < e.seqs(); ++r) {
        e.select(r);
        more.push_back(&e.control_block());
      }
      e.select(0);
      d.attach_sessions(*ctx.back(), target(e.model()), more);
      if (rows_drafter(e)) {
        more.insert(more.begin(), &e.control_block());   // the batched draft (beside the row lists)
        d.attach_rows(*ctx.back(), target(e.model()), more);
      }
    }
  }
  // whether the batched draft (and with it the row lists, build_rows) serves several requests: Qwen4-35B-A3B's
  // drafter only (Qwen3.8-Flash-Next's keeps a request a thread; its batched draft is not built)
  template <class E>
  static bool rows_drafter(const E& e) {
    return rows_drafter(e.model().desc);
  }
  static bool rows_drafter(const model::Qwen4ExpDesc& d) { return runtime::qwen4exp::rows_drafter(d); }
  // tp: each request's layers' list over its card 0 Control, its head's over its card 1 Control, and their batched draft
  void attach(runtime::qwen4exp::Qwen4ExpTpEngine& e, const std::vector<l0::Context*>& ctx, uint32_t max_len) {
    std::vector<const l0::Mem*> layers, heads;
    for (uint32_t r = 0; r < e.seqs(); ++r) {
      e.select(r);
      layers.push_back(&e.control_block(0));
      heads.push_back(&e.control_block(1));
    }
    e.select(0);
    d.attach_split(*ctx[0], *ctx[1], target(e.model()), layers, heads, max_len,
                   {e.model().parts[0].lm_head.get(), e.model().parts[1].lm_head.get()});
    // the batched draft: built for Qwen4-35B-A3B's drafter at a TP card's shapes (dflash_capture.cc's draft_seqs);
    // Qwen3.8-Flash-Next's requests each draft their own block
    if (e.seqs() > 1 && rows_drafter(e)) d.attach_split_rows(*ctx[0], *ctx[1], target(e.model()), layers, heads);
  }

  std::unique_ptr<loader::DeviceWeight> head;   // tp: card 1's whole int8 head
  runtime::dflash::DFlashDrafter d;

 private:
  static loader::DFlashWeights with_candidates(l0::Context& ctx, loader::DFlashWeights w,
                                               const loader::DeviceWeight& int8_head) {
    const auto t0 = std::chrono::steady_clock::now();
    w.candidate_head = loader::candidate_head2(ctx, int8_head, w.bytes);
    w.candidate_bits = 2;
    w.candidates = kernels::dflash::kFlashNextCandidates;
    std::print(stderr, "DFlash candidate head: int2 g64 copy of the int8 head, top {:d} rescored exactly, {:.1f} s\n",
               w.candidates, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return w;
  }
};

}  // namespace cli::qwen4exp
