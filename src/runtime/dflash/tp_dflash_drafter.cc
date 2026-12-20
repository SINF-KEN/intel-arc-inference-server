#include "runtime/dflash/tp_dflash_drafter.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "kernels/dflash_dims.h"
#include "model/qwen35.h"
#include "runtime/dflash/dflash_rows.h"
#include "runtime/dflash/dflash_sizes.h"

namespace runtime::dflash {

namespace {
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::dflash::TpDFlashDrafter: " + what);
}
// The whole drafter's descriptor from a card's half (model::dflash_tp_card_desc's inverse) - the snapshot key's.
model::DFlashDesc whole_desc(model::DFlashDesc d) {
  d.q_heads *= 2;
  d.kv_heads *= 2;
  d.inter *= 2;
  return d;
}
// card r's target as its draft list reads it: the whole embedding, the card's half of the head
DFlashTarget card_target(const TpEngine& e, uint32_t r) {
  const loader::LoadedModel& m = e.model(r);
  DFlashTarget t;
  t.embed = &m.embed;
  t.head = &m.linears.at({loader::kTopLevel, model::LinearId::LmHead});
  t.vocab_rows = model::Qwen35::kVocab;
  t.vocab_used = m.desc->vocab_used;
  return t;
}
}  // namespace

// Each half's control block and readback in device memory with the host's copies (DFlashBuffers' host_copies, as the
// one-card drafter): the host's writes between lists (a commit's projection rows, the draft's parameters) no longer
// migrate a shared page - Qwen3.8 tp's commit 0.20 -> 0.01 ms a round, ~82 us a card in the projection's two writes.
TpDFlashDrafter::Half::Half(l0::Context& c, loader::DFlashWeights wt, uint32_t max_len, uint32_t max_k,
                            const CaptureOptions& opt, uint32_t seqs)
    : ctx(c),
      w(std::move(wt)),
      b(c, w.desc, w.target_hidden, w.candidate_head ? w.candidate_head->shape.N : 0, max_len, w.format, true, true,
        seqs > 1 ? seqs_rows(w.format, bool(w.candidate_head)) : std::max(w.desc.block, kernels::dflash::kM), true),
      k_max(max_k),
      imm(l0::CmdList::immediate(c)) {
  project.push_back(std::make_unique<CapturedStep>(build_dflash_project(c, w, b, opt)));
}

uint32_t TpDFlashDrafter::Half::window() const {
  uint32_t win = 0;
  for (uint32_t l = 0; l < w.desc.layers; ++l)
    win = std::max(win, w.desc.window[l] ? w.desc.window[l] : std::numeric_limits<uint32_t>::max());
  return win;
}

l0::CmdList& TpDFlashDrafter::Half::projection(uint32_t pos, uint32_t n) {
  const uint32_t most = std::max(w.desc.block, kernels::dflash::kM);   // DSpine's block of 16
  require(n >= 1 && n <= most, "a projection takes 1.." + std::to_string(most) + " rows, not " + std::to_string(n));
  require(size_t(pos) + n <= size_t(b.max_len) + w.desc.block,
          "positions " + std::to_string(pos) + " + " + std::to_string(n) + " are past the RoPE table");
  b.session(cur).ctl()->proj_pos = pos;
  b.session(cur).ctl()->proj_n = n;
  return project.at(cur)->list;
}

// the selected session's ring (every session's ring is session 0's size)
void TpDFlashDrafter::Half::save_ring(l0::CmdList& i, void* host) const {
  auto* h = static_cast<uint8_t*>(host);
  const DFlashBuffers::Session x = const_cast<DFlashBuffers&>(b).session(cur);
  i.copy(h, x.ring_k->ptr(), x.ring_k->size());
  i.copy(h + x.ring_k->size(), x.ring_v->ptr(), x.ring_v->size());
}

void TpDFlashDrafter::Half::load_ring(l0::CmdList& i, const void* host) {
  const auto* h = static_cast<const uint8_t*>(host);
  const DFlashBuffers::Session x = b.session(cur);
  i.copy(x.ring_k->ptr(), h, x.ring_k->size());
  i.copy(x.ring_v->ptr(), h + x.ring_k->size(), x.ring_v->size());
}

TpDFlashDrafter::TpDFlashDrafter(std::array<l0::Context*, 2> ctx, std::array<loader::DFlashWeights, 2> halves,
                                 uint32_t max_len, uint32_t max_k, const CaptureOptions& opt, uint32_t seqs)
    : opt_(opt) {
  for (uint32_t r = 0; r < 2; ++r) {
    const loader::DFlashWeights& w = halves[r];
    require(ctx[r] != nullptr && (w.desc.v2() || w.desc.dspine()) && w.candidate_head &&
                w.format != loader::DraftFormat::Bf16 && (!w.desc.dspine() || seqs == 1),
            "card " + std::to_string(r) + "'s half is not a DFlash 2 drafter with the candidate head in int8 or int4, "
            "or DSpine's int4 export on one sequence (the TP lists are built for those)");
    require(max_k >= 1 && max_k <= w.desc.max_k() && (w.desc.dspine() || max_k <= kernels::dflash::kR),
            "max_k " + std::to_string(max_k) + " is outside 1.." + std::to_string(w.desc.max_k()));
  }
  require(halves[0].desc.q_heads == halves[1].desc.q_heads && halves[0].format == halves[1].format &&
              halves[0].candidate_bits == halves[1].candidate_bits &&
              halves[0].candidates == halves[1].candidates,
          "the two halves are not one drafter's");
  for (uint32_t r = 0; r < 2; ++r)
    half_[r] = std::make_unique<Half>(*ctx[r], std::move(halves[r]), max_len, max_k, opt, seqs);
  // The store's name: the whole drafter's (DFlashDrafter's key: its shapes, format and norms) - the snapshot's ring is
  // one card's layout, so a snapshot moves between one card and TP.
  const loader::DFlashWeights& w = half_[0]->w;
  std::vector<uint8_t> norms(w.hidden_norm->size() + w.final_norm->size());
  half_[0]->imm.copy(norms.data(), w.hidden_norm->ptr(), w.hidden_norm->size());
  half_[0]->imm.copy(norms.data() + w.hidden_norm->size(), w.final_norm->ptr(), w.final_norm->size());
  key_ = drafter_key(whole_desc(w.desc), w.format, norms.data(), norms.size());
}

void TpDFlashDrafter::add_sessions(uint32_t n) {
  require(half_[0]->draft.empty(), "add_sessions() after attach()");
  for (uint32_t r = 0; r < 2; ++r) {
    Half& h = *half_[r];
    h.b.add_sessions(h.ctx, n);
    for (uint32_t s = uint32_t(h.project.size()); s < n; ++s)
      h.project.push_back(std::make_unique<CapturedStep>(build_dflash_project(h.ctx, h.w, h.b, opt_, s)));
    // the rows projection at the row lists' 32 rows (a half's SEQS store is built at kSeqsRows only)
    if (n > 1 && h.b.draft_rows == kernels::dflash::kSeqsRows && h.w.format == loader::DraftFormat::Int4G64)
      h.rows_project = std::make_unique<CapturedStep>(
          build_dflash_project_rows(h.ctx, h.w, h.b, n, opt_, kernels::dflash::kSeqsRows));
  }
}

std::array<l0::CmdList*, 2> TpDFlashDrafter::rows_projection(const std::vector<TapDrafter::RowsCommit>& commits) {
  require(half_[0]->rows_project != nullptr, "rows_projection without the rows projection (several slots, int4)");
  std::vector<ProjBlock> blocks;
  for (const TapDrafter::RowsCommit& c : commits) blocks.push_back({c.slot, c.row0, c.n, c.pos});
  for (uint32_t r = 0; r < 2; ++r)   // the same table on both halves
    fill_proj_table(half_[r]->b.proj_seqs->as<uint32_t>(), kernels::dflash::kSeqsRows, kernels::dflash::kSeqs, blocks);
  return {&half_[0]->rows_project->list, &half_[1]->rows_project->list};
}

void TpDFlashDrafter::select(uint32_t slot) {
  require(slot < half_[0]->project.size(), "session " + std::to_string(slot) + " of " +
                                               std::to_string(half_[0]->project.size()));
  for (uint32_t r = 0; r < 2; ++r) half_[r]->cur = slot;
}

const DFlashDraftOut& TpDFlashDrafter::readback() const {
  return *const_cast<DFlashBuffers&>(half_[0]->b).session(half_[0]->cur).readback();
}

void TpDFlashDrafter::attach(TpEngine& e) {
  require(half_[0]->draft.empty(), "attach() twice");
  require(e.tap_drafter() == this, "the engine was not built with this drafter (TpEngine(..., &drafter))");
  require(e.slots() == half_[0]->project.size(), "the engine's slots are not the drafter's sessions (add_sessions)");
  for (uint32_t r = 0; r < 2; ++r) {
    Half& h = *half_[r];
    require(e.max_len() <= h.b.max_len, "the engine's positions are past the drafter's buffers'");
    const DFlashTarget t = card_target(e, r);
    // one session: today's lists over the card's Control; several: each slot's over its own Control on this card
    if (e.slots() == 1) {
      h.draft.push_back(std::make_unique<CapturedStep>(
          build_dflash_draft_tp(h.ctx, h.w, t, h.b, e.buffers(r).control, e.link(r, h.w.desc.dspine()), opt_)));
      h.tail.push_back(std::make_unique<CapturedStep>(build_dflash_tail(h.ctx, h.w, h.b, e.buffers(r).control, opt_)));
      continue;
    }
    std::vector<const void*> ctrls;
    for (uint32_t s = 0; s < e.slots(); ++s) {
      const void* control = e.slot_device_control(s, r);
      ctrls.push_back(control);
      h.draft.push_back(std::make_unique<CapturedStep>(
          build_dflash_draft_tp(h.ctx, h.w, t, h.b, control, s, e.link(r), opt_)));
      h.tail.push_back(std::make_unique<CapturedStep>(build_dflash_tail(h.ctx, h.w, h.b, control, s, opt_)));
    }
    // the batched draft at 16 and 32 rows where the scratch is (the int4 drafter beside several slots) and the engine
    // has the 32-row landing its all-reduces cross on
    if (h.b.draft_rows == kernels::dflash::kSeqsRows && e.max_rows() == TpEngine::kMaxWideRows)
      for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t rows = i ? kernels::dflash::kSeqsRows : kernels::dflash::kSeqsRowsHalf;
        h.seqs_draft[i] = std::make_unique<CapturedStep>(
            build_dflash_draft_tp_seqs(h.ctx, h.w, t, h.b, ctrls, e.link(r, true), opt_, rows));
        h.seqs_tail[i] = std::make_unique<CapturedStep>(build_dflash_tail_seqs(h.ctx, h.w, h.b, ctrls, opt_, rows));
      }
  }
}

void TpDFlashDrafter::recapture_draft(TpEngine& e, std::array<ProfileEvents*, 2> prof,
                                      std::array<ProfileEvents*, 2> project) {
  require(half_[0]->draft.size() == 1, "recapture_draft: one session, attached");
  for (uint32_t r = 0; r < 2; ++r) {
    Half& h = *half_[r];
    CaptureOptions opt = opt_;
    opt.profile = prof[r];
    h.draft[0] = std::make_unique<CapturedStep>(build_dflash_draft_tp(
        h.ctx, h.w, card_target(e, r), h.b, e.buffers(r).control, e.link(r, h.w.desc.dspine()), opt));
    opt.profile = project[r];
    h.project[0] = std::make_unique<CapturedStep>(build_dflash_project(h.ctx, h.w, h.b, opt));
  }
}

std::array<l0::CmdList*, 2> TpDFlashDrafter::draft_seqs(const std::vector<SeqsRun>& runs) {
  namespace kd = kernels::dflash;
  require(batched() && !runs.empty() && runs.size() <= kd::kSeqs,
          "draft_seqs: " + std::to_string(runs.size()) + " runs (1.." + std::to_string(kd::kSeqs) +
              " beside the batched draft)");
  // DFlashDrafter::draft_rows' table: the blocks packed into the 16-row list where they fit, else the 32-row one
  std::vector<uint32_t> need;
  for (const SeqsRun& x : runs) need.push_back(x.k + 1);
  constexpr SeqsList kLists[] = {{kd::kSeqsRowsHalf, kd::kSeqs}, {kd::kSeqsRows, kd::kSeqs}};
  const RowsPack p = pack_rows(need, kLists);
  std::vector<SeqsBlock> blocks;
  for (size_t i = 0; i < runs.size(); ++i) {
    const SeqsRun& x = runs[i];
    require(x.slot < half_[0]->project.size() && x.k >= 1 && x.k <= half_[0]->k_max,
            "draft_seqs: slot " + std::to_string(x.slot) + " at k " + std::to_string(x.k) +
                " (outside the sessions or past the drafter's K)");
    DFlashCtl c{};
    set_draft_params(c, half_[0]->w.desc, x.k, x.temperature, x.seed);
    blocks.push_back({x.slot, p.row0[i], x.k + 1, x.pos, c.k, x.anchor, c.temperature, c.seed_lo, c.seed_hi});
  }
  for (uint32_t r = 0; r < 2; ++r) fill_seqs_table(half_[r]->b.seqs->as<uint32_t>(), p.rows, kd::kSeqs, blocks);
  seqs_rows_ = p.rows;
  const uint32_t i = p.rows == kd::kSeqsRows;
  return {&half_[0]->seqs_draft[i]->list, &half_[1]->seqs_draft[i]->list};
}

std::array<l0::CmdList*, 2> TpDFlashDrafter::merge_seqs() {
  require(batched() && seqs_rows_ != 0, "merge_seqs without the batched draft");
  for (uint32_t j = 0; j + 1 < seqs_rows_; ++j) merge_row(j);
  const uint32_t i = seqs_rows_ == kernels::dflash::kSeqsRows;
  return {&half_[0]->seqs_tail[i]->list, &half_[1]->seqs_tail[i]->list};
}

TapSink& TpDFlashDrafter::card(uint32_t r) {
  require(r < 2, "card " + std::to_string(r));
  return *half_[r];
}

bool TpDFlashDrafter::project_wide(uint32_t r, prefill::Context& cx, prefill::KernelCache& kc, PrefillScratch& s,
                                   const void* taps, uint32_t pos, uint32_t n) {
  require(r < 2, "card " + std::to_string(r));
  return dflash::project_wide(cx, kc, s, half_[r]->w, half_[r]->b, taps, pos, n, half_[r]->cur);
}

std::array<l0::CmdList*, 2> TpDFlashDrafter::draft_lists(uint32_t k, float temperature, uint64_t seed) {
  require(!half_[0]->draft.empty(), "draft before attach");
  for (uint32_t r = 0; r < 2; ++r)
    set_draft_params(*half_[r]->b.session(half_[r]->cur).ctl(), half_[r]->w.desc, k, temperature, seed);
  return {&half_[0]->draft.at(half_[0]->cur)->list, &half_[1]->draft.at(half_[1]->cur)->list};
}

std::array<l0::CmdList*, 2> TpDFlashDrafter::merge() {
  for (uint32_t j = 0; j + 1 < half_[0]->w.desc.block; ++j) merge_row(j);
  return {&half_[0]->tail.at(half_[0]->cur)->list, &half_[1]->tail.at(half_[1]->cur)->list};
}

void TpDFlashDrafter::merge_row(uint32_t j) {
  constexpr uint32_t T = kernels::dflash::kTopK;
  struct C {
    uint32_t id;
    float v, base;   // the exact head score (the order) and DSpine's base logit, which travels with its pick
  };
  const auto better = [](const C& a, const C& b) {
    const bool ra = a.id < model::Qwen35::kVocab, rb = b.id < model::Qwen35::kVocab;   // a real id beats none
    if (ra != rb) return ra;
    return a.v > b.v || (a.v == b.v && a.id < b.id);
  };
  uint32_t* ids[2] = {half_[0]->b.cand_host->as<uint32_t>(), half_[1]->b.cand_host->as<uint32_t>()};
  float* vals[2] = {half_[0]->b.unary_host->as<float>(), half_[1]->b.unary_host->as<float>()};
  float* base[2] = {half_[0]->b.ds_base_host ? half_[0]->b.ds_base_host->as<float>() : nullptr,
                    half_[1]->b.ds_base_host ? half_[1]->b.ds_base_host->as<float>() : nullptr};
  C row[2 * T];
  for (uint32_t r = 0; r < 2; ++r)
    for (uint32_t i = 0; i < T; ++i)
      row[r * T + i] = {ids[r][j * T + i], vals[r][j * T + i], base[r] ? base[r][j * T + i] : 0.0f};
  std::stable_sort(row, row + 2 * T, better);
  for (uint32_t r = 0; r < 2; ++r)
    for (uint32_t i = 0; i < T; ++i) {
      ids[r][j * T + i] = row[i].id;
      vals[r][j * T + i] = row[i].v;
      if (base[r]) base[r][j * T + i] = row[i].base;
    }
}

size_t TpDFlashDrafter::ring_bytes() const { return half_[0]->ring_bytes() + half_[1]->ring_bytes(); }

// One card's ring layout: [layers][slots][kv heads][head_dim] bf16, K then V - card 0's heads first in every slot.
void TpDFlashDrafter::save_ring(void* host) const {
  const size_t half = half_[0]->ring_bytes(), head_run = size_t(half_[0]->w.desc.kv_n()) * 2;
  std::vector<uint8_t> h[2] = {std::vector<uint8_t>(half), std::vector<uint8_t>(half)};
  for (uint32_t r = 0; r < 2; ++r) half_[r]->save_ring(half_[r]->imm, h[r].data());
  auto* out = static_cast<uint8_t*>(host);
  for (size_t run = 0; run < half / head_run; ++run)
    for (uint32_t r = 0; r < 2; ++r) {
      std::memcpy(out, h[r].data() + run * head_run, head_run);
      out += head_run;
    }
}

void TpDFlashDrafter::load_ring(const void* host) {
  const size_t half = half_[0]->ring_bytes(), head_run = size_t(half_[0]->w.desc.kv_n()) * 2;
  std::vector<uint8_t> h[2] = {std::vector<uint8_t>(half), std::vector<uint8_t>(half)};
  const auto* in = static_cast<const uint8_t*>(host);
  for (size_t run = 0; run < half / head_run; ++run)
    for (uint32_t r = 0; r < 2; ++r) {
      std::memcpy(h[r].data() + run * head_run, in, head_run);
      in += head_run;
    }
  for (uint32_t r = 0; r < 2; ++r) half_[r]->load_ring(half_[r]->imm, h[r].data());
}

}  // namespace runtime::dflash
