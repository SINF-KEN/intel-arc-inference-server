#include "runtime/dflash/dflash_drafter.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "kernels/dflash_dims.h"
#include "kernels/dflash_kernels.h"   // kTpVocabHalf
#include "runtime/dflash/dflash_sizes.h"

namespace runtime::dflash {

namespace {
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::dflash::DFlashDrafter: " + what);
}
uint32_t checked_max_k(const model::DFlashDesc& d, uint32_t k) {
  const uint32_t most = d.dspine() ? d.max_k() : std::min(d.max_k(), kernels::dflash::kR);   // DSpine's block: 15
  require(k >= 1 && k <= most, "max_k " + std::to_string(k) + " is outside 1.." + std::to_string(most) +
                                   " (the drafter's block of " + std::to_string(d.block) + ")");
  return k;
}
}  // namespace

DFlashDrafter::DFlashDrafter(l0::Context& ctx, loader::DFlashWeights w, uint32_t head_rows, uint32_t max_len,
                             uint32_t max_k, uint32_t seqs, bool eight)
    : w_(std::move(w)),
      b_(ctx, w_.desc, w_.target_hidden, head_rows, max_len, w_.format, bool(w_.candidate_head), false,
         seqs > 1 ? seqs_rows(w_.format, bool(w_.candidate_head), eight && seqs > kernels::dflash::kSeqs)
                  : std::max(w_.desc.block, kernels::dflash::kM),
         true),
      max_k_(checked_max_k(w_.desc, max_k)),
      project_(build_dflash_project(ctx, w_, b_)) {
  // the store's name for this drafter - its shapes, format and the two norms' weights as loaded.
  std::vector<uint8_t> norms(w_.hidden_norm->size() + w_.final_norm->size());
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  imm.copy(norms.data(), w_.hidden_norm->ptr(), w_.hidden_norm->size());
  imm.copy(norms.data() + w_.hidden_norm->size(), w_.final_norm->ptr(), w_.final_norm->size());
  key_ = drafter_key(w_.desc, w_.format, norms.data(), norms.size(), w_.packed);
}

void DFlashDrafter::save_ring(l0::CmdList& imm, void* host) const {
  auto* h = static_cast<uint8_t*>(host);
  const DFlashBuffers::Session x = ses();
  imm.copy(h, x.ring_k->ptr(), x.ring_k->size());
  imm.copy(h + x.ring_k->size(), x.ring_v->ptr(), x.ring_v->size());
}

void DFlashDrafter::load_ring(l0::CmdList& imm, const void* host) {
  const auto* h = static_cast<const uint8_t*>(host);
  const DFlashBuffers::Session x = ses();
  imm.copy(x.ring_k->ptr(), h, x.ring_k->size());
  imm.copy(x.ring_v->ptr(), h + x.ring_k->size(), x.ring_v->size());
}

void DFlashDrafter::reset(l0::CmdList& imm) {
  if (b_.sessions.empty())
    b_.zero(imm);
  else
    b_.zero_session(imm, cur_);   // the selected slot's session; the shared scratch is written before read
}

void DFlashDrafter::add_turn_sessions(l0::Context& ctx, uint32_t n) {
  require(draft_ == nullptr && b_.sessions.empty(), "add_sessions() after attach() or twice");
  b_.add_sessions(ctx, n);
  for (uint32_t q = 1; q < n; ++q) projects_.push_back(build_dflash_project(ctx, w_, b_, {}, q));
}

void DFlashDrafter::add_sessions(l0::Context& ctx, uint32_t n) {
  add_turn_sessions(ctx, n);
  if (n > 1) rows_project_ = std::make_unique<CapturedStep>(build_dflash_project_rows(ctx, w_, b_, n));
  if (n > 1 && b_.draft_rows > kernels::dflash::kM)
    rows_project_w_ = std::make_unique<CapturedStep>(build_dflash_project_rows(ctx, w_, b_, n, {}, b_.draft_rows));
}

l0::CmdList& DFlashDrafter::rows_projection(const std::vector<RowsCommit>& commits) {
  require(rows_project_ != nullptr, "rows_projection() without sessions");
  namespace kd = kernels::dflash;
  // the 8-row list while the commits fit it, else the kSeqsRows one (the table at that list's M).
  uint32_t end = 0;
  for (const RowsCommit& c : commits) end = std::max(end, c.row0 + c.n);
  const uint32_t M = end <= kd::kM ? kd::kM : kd::kSeqsRows;
  require(M == kd::kM || rows_project_w_, "rows commits past row " + std::to_string(kd::kM) + " without the wide list");
  uint32_t* t = b_.proj_seqs->as<uint32_t>();
  std::fill(t, t + M + 8 * kd::kSeqs, 0u);
  std::fill(t, t + M, 0xFFFFFFFFu);
  for (const RowsCommit& c : commits) {
    require(c.slot < sessions() && c.n >= 1 && c.row0 + c.n <= M,
            "a rows commit of slot " + std::to_string(c.slot) + " outside the rows");
    for (uint32_t r = c.row0; r < c.row0 + c.n; ++r) t[r] = c.slot;
    t[M + 8 * c.slot] = c.row0;
    t[M + 8 * c.slot + 1] = c.n;
    t[M + 8 * c.slot + 2] = c.pos;
  }
  return (M == kd::kM ? rows_project_ : rows_project_w_)->list;
}

void DFlashDrafter::select(uint32_t slot) {
  require(slot < sessions(), "no session " + std::to_string(slot) + " (the drafter has " + std::to_string(sessions()) +
                                 ")");
  cur_ = slot;
}

void DFlashDrafter::attach(Engine& e) {
  require(draft_ == nullptr, "attach() twice");
  require(e.tap_drafter() == this, "the engine was not built with this drafter (Engine(..., &drafter))");
  require(e.slots() == sessions(), "the engine has " + std::to_string(e.slots()) + " slots, the drafter " +
                                       std::to_string(sessions()) + " sessions");
  attach_target(e.context(), e.model(), e.buffers().control, e.buffers().max_len);
  std::vector<const void*> ctrls{e.buffers().control.ptr()};
  for (uint32_t q = 1; q < e.slots(); ++q) {
    drafts_.push_back(build_dflash_draft(e.context(), w_, dflash_target(e.model()), b_,
                                         e.slot_view(q).control, q));
    ctrls.push_back(e.slot_view(q).control);
  }
  if (e.slots() > 1)
    seqs_draft_ = std::make_unique<CapturedStep>(
        build_dflash_draft_seqs(e.context(), w_, dflash_target(e.model()), b_, ctrls));
  if (e.slots() > 1 && b_.draft_rows > kernels::dflash::kM)   // four blocks
    seqs_draft_w_ = std::make_unique<CapturedStep>(build_dflash_draft_seqs(
        e.context(), w_, dflash_target(e.model()), b_, ctrls, {}, b_.draft_rows));
  engine_ = &e;
}

void DFlashDrafter::draft_rows(Engine& e, const std::vector<DraftRun>& runs) {
  require(engine_ == &e && seqs_draft_, "draft_rows() before attach() to an engine of several slots");
  draft_rows_with(
      runs,
      [&e](uint32_t slot) {
        const Engine::SlotView v = e.slot_view(slot);
        return SlotAt{v.control->pos, v.len, v.control->cur_token[0]};
      },
      [&e](l0::CmdList& list) { e.replay_aux(list); });
}

void DFlashDrafter::attach_rows(l0::Context& ctx, const DFlashTarget& target,
                                const std::vector<const l0::Mem*>& controls) {
  require(draft_ != nullptr && head_ == nullptr && !seqs_draft_ && controls.size() == sessions() &&
              controls.size() >= 2,
          "attach_rows() before attach_sessions, twice, or not a Control a session");
  std::vector<const void*> ctrls;
  for (const l0::Mem* c : controls) ctrls.push_back(c->ptr());
  // past kSeqs sessions two groups (each of 2..kSeqs), a list each; the int4 drafter's four blocks a list each too
  group1_ = sessions() > kernels::dflash::kSeqs ? (sessions() + 1) / 2 : 0;
  const uint32_t end0 = group1_ ? group1_ : sessions();
  const auto build = [&](uint32_t rows, std::unique_ptr<CapturedStep>& g0, std::unique_ptr<CapturedStep>& g1) {
    g0 = std::make_unique<CapturedStep>(
        build_dflash_draft_seqs(ctx, w_, target, b_, {ctrls.begin(), ctrls.begin() + end0}, {}, rows));
    if (group1_)
      g1 = std::make_unique<CapturedStep>(build_dflash_draft_seqs(
          ctx, w_, target, b_, {ctrls.begin() + group1_, ctrls.end()}, {}, rows, group1_));
  };
  build(kernels::dflash::kM, seqs_draft_, seqs_draft1_);
  if (b_.draft_rows > kernels::dflash::kM) build(b_.draft_rows, seqs_draft_w_, seqs_draft1_w_);
}

CapturedStep& DFlashDrafter::seqs_list(uint32_t g, bool wide, bool head) const {
  const std::unique_ptr<CapturedStep>& l =
      head ? (g ? (wide ? seqs_head1_w_ : seqs_head1_) : (wide ? seqs_head_w_ : seqs_head_))
           : (g ? (wide ? seqs_draft1_w_ : seqs_draft1_) : (wide ? seqs_draft_w_ : seqs_draft_));
  require(l != nullptr, std::string("no batched ") + (head ? "head" : "draft") + " list of group " + std::to_string(g) +
                            " at " + std::to_string(wide ? kernels::dflash::kSeqsRows : kernels::dflash::kM) +
                            " rows");
  return *l;
}

std::array<std::vector<DFlashDrafter::DraftRun>, 2> DFlashDrafter::by_group(const std::vector<DraftRun>& runs) const {
  std::array<std::vector<DraftRun>, 2> g;
  for (const DraftRun& r : runs) g[group_of(r.slot)].push_back(r);
  return g;
}

void DFlashDrafter::draft_rows_with(const std::vector<DraftRun>& runs, const std::function<SlotAt(uint32_t)>& at,
                                    const std::function<void(l0::CmdList&)>& replay) {
  require(seqs_draft_ != nullptr && seqs_head_ == nullptr,
          "draft_rows() before attach() to an engine of several slots (a split draft: its layers and head)");
  const auto g = by_group(runs);
  for (uint32_t i = 0; i < 2; ++i)   // a replay a group
    if (!g[i].empty()) replay(seqs_list(i, rows_table(i ? group1_ : 0, g[i], at), false).list);
  check_rows(runs);
}

void DFlashDrafter::draft_rows_with(const std::vector<DraftRun>& runs, const std::function<SlotAt(uint32_t)>& at,
                                    const std::function<void(l0::CmdList&)>& layers,
                                    const std::function<void(l0::CmdList&)>& head) {
  require(seqs_head_ != nullptr, "the split batched draft before attach_split_rows");
  const auto g = by_group(runs);
  if (one_pass(g)) {   // every request's block in one pair of replays
    rows_table(0, runs, at, true);
    layers(seqs_draft8_->list);
    head(seqs_head8_->list);
    check_rows(runs);
    return;
  }
  for (uint32_t i = 0; i < 2; ++i) {   // a pair of replays a group
    if (g[i].empty()) continue;
    const bool wide = rows_table(i ? group1_ : 0, g[i], at);
    layers(seqs_list(i, wide, false).list);
    head(seqs_list(i, wide, true).list);
  }
  check_rows(runs);
}

bool DFlashDrafter::one_pass(const std::array<std::vector<DraftRun>, 2>& g) const {
  if (!seqs_draft8_) return false;
  for (const std::vector<DraftRun>& x : g) {
    uint32_t need = 0;
    for (const DraftRun& r : x) need += r.k + 1;
    if (need <= kernels::dflash::kM) return false;
  }
  return true;
}

void DFlashDrafter::check_rows(const std::vector<DraftRun>& runs) {
  for (const DraftRun& r : runs)
    require(b_.session(r.slot).readback()->k == r.k, "slot " + std::to_string(r.slot) + "'s batched draft drafted " +
                                                         std::to_string(b_.session(r.slot).readback()->k) + " ids");
}

bool DFlashDrafter::rows_table(uint32_t z0, const std::vector<DraftRun>& runs,
                               const std::function<SlotAt(uint32_t)>& at, bool eight) {
  namespace kd = kernels::dflash;
  // the runs packed into the 8-row list while they fit it, else each its own block of the
  // kSeqsRows list (block i at rows kM i ..: every block's rows at the DPAS part's row block).
  uint32_t need = 0;
  for (const DraftRun& r : runs) need += r.k + 1;
  const bool wide = need > kd::kM;
  require(!eight || (seqs_draft8_ && wide && runs.size() <= kd::kSeqsWide),
          "the eight-block draft for " + std::to_string(runs.size()) + " runs of " + std::to_string(need) + " rows");
  require(eight || !wide || (b_.draft_rows >= kd::kSeqsRows && runs.size() <= kd::kSeqs),
          std::to_string(need) + " draft rows: the batched draft takes " + std::to_string(draft_rows_max()));
  const uint32_t M = eight ? kd::kSeqsRowsWide : wide ? kd::kSeqsRows : kd::kM;
  const uint32_t slots = eight ? kd::kSeqsWide : kd::kSeqs;
  uint32_t* t = b_.seqs->as<uint32_t>();
  std::fill(t, t + M + 8 * slots, 0u);
  std::fill(t, t + M, 0xFFFFFFFFu);
  uint32_t row = 0;
  for (const DraftRun& r : runs) {
    // block z of the group's list is session z0 + z (the table's slots the group's)
    const uint32_t z = r.slot - z0;
    require(r.slot >= z0 && r.slot < sessions() && z < slots && t[M + 8 * z + 1] == 0,
            "a run's slot is outside the engine's (or its group's) or twice");
    const SlotAt v = at(r.slot);
    require(r.k >= 1 && r.k <= max_k_ && v.pos + r.k + 1 <= v.len && row + r.k + 1 <= M,
            "slot " + std::to_string(r.slot) + ": k " + std::to_string(r.k) + " at pos " + std::to_string(v.pos) +
                " (rows so far " + std::to_string(row) + ")");
    DFlashCtl c{};   // the same rules and encoding as one slot's draft (set_draft_params)
    set_draft_params(c, w_.desc, r.k, r.temperature, r.seed);
    for (uint32_t i = 0; i <= r.k; ++i) t[row + i] = z;
    uint32_t* f = t + M + 8 * z;
    f[0] = row;
    f[1] = r.k + 1;
    f[2] = v.pos;
    f[3] = c.k;
    f[4] = v.anchor;
    std::memcpy(&f[5], &c.temperature, 4);
    f[6] = c.seed_lo;
    f[7] = c.seed_hi;
    row = wide ? row + kd::kM : row + r.k + 1;
  }
  if (hs_.seqs) std::memcpy(hs_.seqs->ptr(), t, (M + 8 * slots) * sizeof(uint32_t));   // the split head's copy
  return wide;
}

void DFlashDrafter::attach_target(l0::Context& ctx, const loader::LoadedModel& target, const l0::Mem& control,
                                  uint32_t max_len) {
  attach_target(ctx, dflash_target(target), control, max_len);
}

void DFlashDrafter::attach_target(l0::Context& ctx, const DFlashTarget& target, const l0::Mem& control,
                                  uint32_t max_len) {
  require(draft_ == nullptr, "attach() twice");
  require(max_len == b_.max_len, "the target's max_len " + std::to_string(max_len) +
                                     " is not the drafter's buffers' " + std::to_string(b_.max_len));
  draft_ = std::make_unique<CapturedStep>(build_dflash_draft(ctx, w_, target, b_, control));
}

void DFlashDrafter::attach_sessions(l0::Context& ctx, const DFlashTarget& target,
                                    const std::vector<const l0::Mem*>& controls) {
  require(draft_ != nullptr && head_ == nullptr && drafts_.empty(), "attach_sessions() before attach_target or twice");
  require(controls.size() + 1 == sessions(), std::to_string(controls.size()) + " further Controls for " +
                                                 std::to_string(sessions()) + " sessions");
  for (uint32_t q = 1; q < sessions(); ++q)
    drafts_.push_back(build_dflash_draft(ctx, w_, target, b_, controls[q - 1]->ptr(), q));
}

void DFlashDrafter::attach_split(l0::Context& layers, l0::Context& head, const DFlashTarget& target,
                                 const std::vector<const l0::Mem*>& layers_control,
                                 const std::vector<const l0::Mem*>& head_control, uint32_t max_len,
                                 std::array<const loader::DeviceWeight*, 2> halves) {
  require(draft_ == nullptr, "attach() twice");
  require(w_.candidate_head && w_.desc.v2() && w_.sel_proj && w_.pred && w_.succ,
          "the split draft is a DFlash 2 drafter with the candidate head");
  require(layers_control.size() == sessions() && head_control.size() == sessions(),
          "a pair of Controls a session (" + std::to_string(sessions()) + ")");
  require(max_len == b_.max_len, "the target's max_len " + std::to_string(max_len) +
                                     " is not the drafter's buffers' " + std::to_string(b_.max_len));
  l0::CmdList imm = l0::CmdList::immediate(head);
  const auto moved = [&](const l0::Mem& m) {   // a copy on the head's card (the layers' card's freed by the caller)
    auto c = std::make_unique<l0::Mem>(head, l0::MemKind::Device, m.size());
    imm.copy(c->ptr(), m.ptr(), m.size());
    return c;
  };
  auto sel = std::make_unique<loader::DeviceWeight>(loader::DeviceWeight{
      std::move(*moved(w_.sel_proj->mem)), w_.sel_proj->scales ? moved(*w_.sel_proj->scales) : nullptr,
      w_.sel_proj->shape, w_.sel_proj->kind});
  w_.sel_proj = std::move(sel);
  w_.pred = moved(*w_.pred);
  w_.succ = moved(*w_.succ);
  // the head card's rows: x, the candidates, cand / unary / hid; the halves' logits and tpart (card 1's half), card 0's
  // and card 1's top 16
  constexpr size_t N = kernels::dflash::kTpVocabHalf;
  const size_t logits = b_.logits.size() / b_.head_rows * N;
  for (const size_t z : {b_.x.size(), b_.candidate->size(), b_.cand.size(), b_.unary.size(), b_.hid->size(), logits,
                         b_.tpart.size(), b_.cand.size(), b_.unary.size(), b_.cand.size(), b_.unary.size()})
    head_mem_.push_back(std::make_unique<l0::Mem>(head, l0::MemKind::Device, z));
  hs_ = {head_mem_[0].get(), head_mem_[1].get(), head_mem_[2].get(), head_mem_[3].get(), head_mem_[4].get()};
  require(halves[0] && halves[1] && w_.candidate_bits == 2 && w_.candidate_head->shape.N == 2 * N &&
              halves[0]->shape.N == N && halves[1]->shape.N == N,
          "the split draft takes the target head's two int8 vocabulary halves of 124160 rows and the 2-bit copy of "
          "the whole");
  // the 2-bit copy's 16-row tiles are row-block-major: card 1's rows are its second half's bytes
  const size_t rows = N / 16 * (w_.candidate_head->shape.K / 64) * 72 * 4;
  require(w_.candidate_head->mem.size() == 2 * rows, "the 2-bit candidate copy is not [248320 / 16][K / 64][72] u32");
  head_mem_.push_back(std::make_unique<l0::Mem>(head, l0::MemKind::Device, rows));
  imm.copy(head_mem_.back()->ptr(), static_cast<const uint8_t*>(w_.candidate_head->mem.ptr()) + rows, rows);
  x_ready_ = std::make_unique<l0::SyncEvent>(layers, std::vector<const l0::Context*>{&layers, &head});
  c_ready_ = std::make_unique<l0::SyncEvent>(layers, std::vector<const l0::Context*>{&layers, &head});
  hs_.heads[0] = halves[0];
  hs_.heads[1] = halves[1];
  hs_.rows1 = head_mem_[11].get();
  hs_.logits = head_mem_[5].get();
  hs_.tpart = head_mem_[6].get();
  hs_.cand0 = head_mem_[7].get();
  hs_.unary0 = head_mem_[8].get();
  hs_.cand1 = head_mem_[9].get();
  hs_.unary1 = head_mem_[10].get();
  hs_.x_ready = x_ready_->handle();
  hs_.c_ready = c_ready_->handle();
  draft_ = std::make_unique<CapturedStep>(build_dflash_draft_layers(layers, w_, target, b_, *layers_control[0], hs_));
  head_ = std::make_unique<CapturedStep>(build_dflash_draft_head(head, w_, target, b_, *head_control[0], hs_));
  for (uint32_t q = 1; q < sessions(); ++q) {
    drafts_.push_back(build_dflash_draft_layers(layers, w_, target, b_, *layers_control[q], hs_, q));
    heads_.push_back(build_dflash_draft_head(head, w_, target, b_, *head_control[q], hs_, q));
  }
}

void DFlashDrafter::attach_split_rows(l0::Context& layers, l0::Context& head, const DFlashTarget& target,
                                      const std::vector<const l0::Mem*>& layers_control,
                                      const std::vector<const l0::Mem*>& head_control) {
  require(head_ != nullptr && !seqs_draft_ && layers_control.size() == sessions() &&
              head_control.size() == sessions() && sessions() >= 2,
          "attach_split_rows() before attach_split, twice, or not a pair of Controls a session");
  std::vector<const void*> lc, hc;
  for (uint32_t q = 0; q < sessions(); ++q) {
    lc.push_back(layers_control[q]->ptr());
    hc.push_back(head_control[q]->ptr());
  }
  // past kSeqs sessions two groups (each of 2..kSeqs), a pair of lists each
  group1_ = sessions() > kernels::dflash::kSeqs ? (sessions() + 1) / 2 : 0;
  // the head's df_select reads the row table on its own card: rows_table() writes this copy beside the layers' one
  head_mem_.push_back(std::make_unique<l0::Mem>(head, l0::MemKind::Shared, b_.seqs->size()));
  std::memset(head_mem_.back()->ptr(), 0, b_.seqs->size());
  hs_.seqs = head_mem_.back().get();
  const auto part = [&](const std::vector<const void*>& c, uint32_t i) {
    return i == 0 ? std::vector<const void*>(c.begin(), c.begin() + (group1_ ? group1_ : sessions()))
                  : std::vector<const void*>(c.begin() + group1_, c.end());
  };
  // a pair of lists a group at `rows` (the int4 drafter's four blocks too)
  const auto build = [&](uint32_t rows, std::array<std::unique_ptr<CapturedStep>*, 2> d,
                         std::array<std::unique_ptr<CapturedStep>*, 2> h) {
    for (uint32_t i = 0; i < (group1_ ? 2u : 1u); ++i) {
      *d[i] = std::make_unique<CapturedStep>(
          build_dflash_draft_layers_seqs(layers, w_, target, b_, part(lc, i), hs_, {}, i ? group1_ : 0, rows));
      *h[i] = std::make_unique<CapturedStep>(
          build_dflash_draft_head_seqs(head, w_, target, b_, part(hc, i), hs_, {}, i ? group1_ : 0, rows));
    }
  };
  build(kernels::dflash::kM, {&seqs_draft_, &seqs_draft1_}, {&seqs_head_, &seqs_head1_});
  if (b_.draft_rows > kernels::dflash::kM)
    build(std::min(b_.draft_rows, kernels::dflash::kSeqsRows), {&seqs_draft_w_, &seqs_draft1_w_},
          {&seqs_head_w_, &seqs_head1_w_});
  if (b_.draft_rows == kernels::dflash::kSeqsRowsWide) {   // one pair over every session
    seqs_draft8_ = std::make_unique<CapturedStep>(
        build_dflash_draft_layers_seqs(layers, w_, target, b_, lc, hs_, {}, 0, b_.draft_rows));
    seqs_head8_ = std::make_unique<CapturedStep>(
        build_dflash_draft_head_seqs(head, w_, target, b_, hc, hs_, {}, 0, b_.draft_rows));
  }
}

const DFlashDraftOut& DFlashDrafter::draft_with(const std::function<void(l0::CmdList&)>& layers,
                                                const std::function<void(l0::CmdList&)>& head, uint32_t k,
                                                float temperature, uint64_t seed) {
  require(head_ != nullptr, "the split draft before attach_split");
  require(k >= 1 && k <= max_k_, "k " + std::to_string(k) + " is outside 1.." + std::to_string(max_k_));
  set_draft_params(*ses().ctl(), w_.desc, k, temperature, seed);
  x_ready_->host_reset();
  c_ready_->host_reset();
  layers(cur_ == 0 ? draft_->list : drafts_.at(cur_ - 1).list);
  head(cur_ == 0 ? head_->list : heads_.at(cur_ - 1).list);
  const DFlashDraftOut& out = *ses().readback();
  require(out.k == k, "the split draft drafted " + std::to_string(out.k) + " ids, not " + std::to_string(k));
  return out;
}

const DFlashDraftOut& DFlashDrafter::draft(Engine& e, uint32_t k, float temperature, uint64_t seed) {
  require(engine_ == &e, "draft() before attach() to this engine");
  require(e.selected() == cur_, "the drafter's session is not the engine's selected slot");
  require(k <= e.max_verify_k(),
          "k " + std::to_string(k) + " is outside 1.." + std::to_string(std::min(max_k_, e.max_verify_k())) +
              " at pos " + std::to_string(e.pos()));
  if (wide_block()) e.control()->wide_cur[0] = e.control()->cur_token[0];   // DSpine's anchor word
  return draft_with([&e](l0::CmdList& list) { e.replay_aux(list); }, k, temperature, seed);
}

const DFlashDraftOut& DFlashDrafter::draft_with(const std::function<void(l0::CmdList&)>& replay, uint32_t k,
                                                float temperature, uint64_t seed) {
  require(draft_ != nullptr && head_ == nullptr,
          "draft before attach (a split draft runs on two cards: draft_with(layers, head))");
  require(k >= 1 && k <= max_k_, "k " + std::to_string(k) + " is outside 1.." + std::to_string(max_k_));
  set_draft_params(*ses().ctl(), w_.desc, k, temperature, seed);
  replay(cur_ == 0 ? draft_->list : drafts_.at(cur_ - 1).list);
  const DFlashDraftOut& out = *ses().readback();
  require(out.k == k, "the draft list drafted " + std::to_string(out.k) + " ids, not " + std::to_string(k));
  return out;
}

uint32_t DFlashDrafter::window() const {
  uint32_t w = 0;
  for (uint32_t l = 0; l < w_.desc.layers; ++l)
    w = std::max(w, w_.desc.window[l] ? w_.desc.window[l] : std::numeric_limits<uint32_t>::max());
  return w;
}

l0::CmdList& DFlashDrafter::projection(uint32_t pos, uint32_t n) {
  const uint32_t rows = std::max(w_.desc.block, kernels::dflash::kM);   // the list's rows: DSpine's 16
  require(n >= 1 && n <= rows, "a projection takes 1.." + std::to_string(rows) + " rows, not " + std::to_string(n));
  require(size_t(pos) + n <= size_t(b_.max_len) + rows,
          "positions " + std::to_string(pos) + " + " + std::to_string(n) + " are past the RoPE table");
  DFlashCtl& c = *ses().ctl();
  c.proj_pos = pos;
  c.proj_n = n;
  return cur_ == 0 ? project_.list : projects_.at(cur_ - 1).list;
}

bool DFlashDrafter::project_wide(prefill::Context& cx, prefill::KernelCache& kc, PrefillScratch& s, const void* taps,
                                 uint32_t pos, uint32_t n) {
  return dflash::project_wide(cx, kc, s, w_, b_, taps, pos, n, cur_);
}

bool DFlashDrafter::project_wide(prefill::Context& cx, prefill::KernelCache& kc, const WideScratch& s, const void* taps,
                                 uint32_t pos, uint32_t n) {
  return dflash::project_wide(cx, kc, s, w_, b_, taps, pos, n, cur_);
}

}  // namespace runtime::dflash
