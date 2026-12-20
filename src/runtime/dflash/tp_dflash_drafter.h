#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "kernels/dflash_dims.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/dflash_loader.h"
#include "runtime/capture.h"
#include "runtime/dflash/dflash_buffers.h"
#include "runtime/dflash/dflash_capture.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/tap_drafter.h"
#include "runtime/tp_engine.h"

// the DFlash drafter split over the two cards of `--parallel tp`, behind
// runtime::TpTapDrafter - runtime::TpEngine's side of it is there. Each card holds its half (loader::load_drafter's
// tp_rank: its 16 q / 4 kv heads of every layer's attention and their ring, its half of every MLP, its vocabulary half
// of the candidate head; fc, the norms, the convolutions and the selector whole) and three lists over it:
//   draft   the block over its half (build_dflash_draft_tp: ten all-reduces with the other card, through the target's
//           crossing), its top 16 candidates a row with their global ids and exact scores (shared memory);
//   tail    the selector over the merged 16 (build_dflash_tail) - drafts into the card's own Control;
//   project the committed rows' taps into its half of the ring (build_dflash_project at the card's shapes); beside
//           several slots (the int4 drafter) also every slot's committed rows of a row step straight from the row
//           lists' taps, one launch a layer (build_dflash_project_rows at kSeqsRows).
// merge(): per draft row the two halves' 16 into the best 16 by exact score, ties to the lower id - the one-card
// re-rank's order over the union of both halves' candidates (which holds every candidate one card's top 80 holds).
//
// Lifetime: load both halves (loader::load_drafter(ctx_r, path, card r's model, format, ..., tp_rank r)) ->
// TpDFlashDrafter d(ctxs, halves, max_len, max_k) -> runtime::TpEngine e(..., &d) -> d.attach(e). It must outlive e.
// Beside the engine's sequence slots (add_sessions, TpTapDrafter's): each session's draft, tail and projection lists on
// both halves, bound to its slot's Control and its own ring; and with `seqs` > 1 slots (the int4 drafter) the batched
// draft and its tail on each half - every slot's block of up to 8 rows packed into one 16- or 32-row list
// (build_dflash_draft_tp_seqs, its all-reduces on the target's 32-row landing; runtime/dflash/dflash_rows.h), the
// merge of both halves' candidates of every row, the selector over them (build_dflash_tail_seqs).
namespace runtime::dflash {

class TpDFlashDrafter final : public TpTapDrafter {
 public:
  // `seqs`: the engine's sequence slots (the batched draft's scratch at four blocks beside several).
  TpDFlashDrafter(std::array<l0::Context*, 2> ctx, std::array<loader::DFlashWeights, 2> halves, uint32_t max_len,
                  uint32_t max_k, const CaptureOptions& opt = {}, uint32_t seqs = 1);
  // Captures each card's draft and tail lists against the engine's card (its target, Control and crossing). Once.
  void attach(TpEngine& e);

  TapSink& card(uint32_t r) override;
  bool project_wide(uint32_t r, prefill::Context& cx, prefill::KernelCache& kc, PrefillScratch& s, const void* taps,
                    uint32_t pos, uint32_t n) override;
  std::array<l0::CmdList*, 2> draft_lists(uint32_t k, float temperature, uint64_t seed) override;
  std::array<l0::CmdList*, 2> merge() override;
  const DFlashDraftOut& readback() const override;
  bool samples() const override { return true; }   // DFlash 2 and DSpine (the TP lists are built for them)
  size_t ring_bytes() const override;
  void save_ring(void* host) const override;
  void load_ring(const void* host) override;
  uint64_t key() const override { return key_; }
  void add_sessions(uint32_t n) override;
  void select(uint32_t slot) override;
  l0::Mem& rows_taps(uint32_t r) override { return *half_.at(r)->b.rows_taps; }
  // the rows projection on each half (the int4 drafter beside several slots: its kSeqsRows list over every session)
  uint32_t rows_projection_rows() const override {
    return half_[0]->rows_project ? kernels::dflash::kSeqsRows : 0;
  }
  std::array<l0::CmdList*, 2> rows_projection(const std::vector<TapDrafter::RowsCommit>& commits) override;
  bool batched() const override { return half_[0]->seqs_draft[1] != nullptr; }
  std::array<l0::CmdList*, 2> draft_seqs(const std::vector<SeqsRun>& runs) override;
  std::array<l0::CmdList*, 2> merge_seqs() override;

  // Tests and probes.
  const loader::DFlashWeights& weights(uint32_t r) const { return half_.at(r)->w; }
  DFlashBuffers& buffers(uint32_t r) { return half_.at(r)->b; }
  const CapturedStep& draft_step(uint32_t r) const { return *half_.at(r)->draft.at(0); }
  const CapturedStep& tail_step(uint32_t r) const { return *half_.at(r)->tail.at(0); }
  const CapturedStep& project_step(uint32_t r) const { return *half_.at(r)->project.at(0); }
  // one session: each card's draft and projection lists captured again against `e`, with prof[r]'s / project[r]'s
  // per-launch events on card r (nullptr: none, the production list)
  void recapture_draft(TpEngine& e, std::array<ProfileEvents*, 2> prof, std::array<ProfileEvents*, 2> project = {});

 private:
  struct Half final : TapSink {
    Half(l0::Context& c, loader::DFlashWeights w, uint32_t max_len, uint32_t max_k, const CaptureOptions& opt,
         uint32_t seqs);
    uint32_t max_k() const override { return k_max; }
    bool wide_block() const override { return w.desc.dspine(); }
    const std::vector<uint32_t>& tap_layers() const override { return w.desc.taps; }
    l0::Mem& taps() override { return *b.session(cur).taps; }
    uint32_t window() const override;
    l0::CmdList& projection(uint32_t pos, uint32_t n) override;
    // one session: the whole drafter half (today's); several: the selected session's ring, taps and control
    void reset(l0::CmdList& imm) override {
      if (b.sessions.empty())
        b.zero(imm);
      else
        b.zero_session(imm, cur);
    }
    size_t bytes() const override { return w.bytes + b.bytes(); }
    size_t ring_bytes() const override { return b.ring_k.size() + b.ring_v.size(); }
    void save_ring(l0::CmdList& imm, void* host) const override;
    void load_ring(l0::CmdList& imm, const void* host) override;
    uint64_t key() const override { return 0; }   // the pair's (TpDFlashDrafter::key)

    l0::Context& ctx;
    loader::DFlashWeights w;
    DFlashBuffers b;
    uint32_t k_max;
    // per session: its projection, draft and tail lists (session 0's: today's), and the selected session
    std::vector<std::unique_ptr<CapturedStep>> project, draft, tail;
    // the batched draft and its tail (several slots) at kSeqsRowsHalf and kSeqsRows rows
    std::array<std::unique_ptr<CapturedStep>, 2> seqs_draft, seqs_tail;
    std::unique_ptr<CapturedStep> rows_project;            // the rows projection (several slots, the int4 drafter)
    uint32_t cur = 0;
    mutable l0::CmdList imm;
  };
  std::array<std::unique_ptr<Half>, 2> half_;
  uint32_t seqs_rows_ = 0;   // the rows of the last batched draft's list (draft_seqs; merge_seqs merges them)
  // One row's merge of both halves' top kTopK (merge, merge_seqs): their candidates' best kTopK by exact score into
  // both halves' cand / unary row j.
  void merge_row(uint32_t j);
  CaptureOptions opt_;
  uint64_t key_ = 0;
};

}  // namespace runtime::dflash
