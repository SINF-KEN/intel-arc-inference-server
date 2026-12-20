// the tp prompt pass, two chunks in flight with the all-reduces on the copy engine.
//
// A chunk's walk is recorded in units (Engine::record_prefill_part): unit 0 runs up to the first all-reduce's part,
// unit i (1..96) starts with all-reduce i - 1's sum and runs to the next part (or, the last, to the chunk's end and
// the head). Two visits' crossings a visit, 48 visits: 96 a chunk. Per crossing and card: the compute list signals
// `ready`; the copy list waits on it, copies the card's part into the other card's landing of the chunk's lane
// (two slots, crossing i in slot i % 2) and signals `sent`; the next unit on each card waits for both cards' `sent`
// (the other's rows are in, its own part may be rewritten) and adds the two parts, card 0's first.
//
// A chunk of at least 64 rows splits its glue rows between the cards (Engine::tp_split_rows): each all-reduce sums
// only the rows a card's glue reads, and after each part's glue a gather writes the card's rows of its output (the
// attention's or the experts' normed inputs; at the end the head's row and the drafter's taps) into the other card,
// which waits for them as for an all-reduce: up to 193 crossings a chunk.
//
// Two lanes (chunk j's scratch is lane j % 2): the lagging chunk's next unit is recorded once the leading chunk has
// committed every visit that unit reaches, so its visit v starts after the leader finished visit v (its caches, rings and
// convolution histories); each unit's crossing then has the other chunk's unit to hide behind. Both cards record the same units in the same order.
// With the prefix cache's hook a chunk that ends at a mid-prompt block end copies each visit's state slots into a
// shadow right after the visit (the next chunk rewrites them a visit later) and the host stores that block end while
// the next chunks run: the copies of block end h are recorded only after the hook stored h - 2.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels/inkling2_kernels.h"
#include "runtime/inkling2/inkling2_media.h"
#include "runtime/inkling2/inkling2_tp_engine.h"
#include "runtime/prefill_chunks.h"

namespace runtime::inkling2 {
namespace {
using D = model::Inkling2Desc;
namespace k = kernels::inkling2;
constexpr uint32_t kCrossings = 4 * D::visit_count + 1;   // a split chunk's all-reduces and gathers, at most
// The bf16 copy of an all-reduce's part (tp_part's fp32 rows), behind them (its rows' capacity x hidden x 6 bytes).
std::byte* packed(const PrefillBuffers& s) {
  return static_cast<std::byte*>(s.tp_part->ptr()) + s.tp_part->size() / 6 * 4;
}
}  // namespace

uint32_t TpEngine::prefill(std::span<const uint32_t> ids, uint32_t cap) {
  if (broken_) throw std::runtime_error("Inkling tp: an all-reduce failed earlier in this session; reset first");
  // TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form
  contract_assert(std::ranges::all_of(ids, [](uint32_t id) { return id < D::vocab; }));
  cap = std::min(cap, chunk_rows(ids.size()));
  const uint32_t base = position(), end = base + uint32_t(ids.size());
  prepare(end, "prefill");
  std::array<uint32_t*, 2> staging{};
  for (uint32_t r = 0; r < 2; ++r) {
    Engine& e = *cards_[r];
    staging[r] = static_cast<uint32_t*>(e.buffers_.prefill.ids->ptr());
    std::copy(ids.begin(), ids.end(), staging[r]);
    e.written_ = std::max(e.written_, end);
    e.prefill_end_ = end;   // the DFlash 2 drafter's in-window rows
    e.ctrl_->pos = end - 1;
    e.ctrl_->n_active = 1;
  }
  const std::array<size_t, 2> first{cards_[0]->kernels_.size(), cards_[1]->kernels_.size()};
  for (auto& e : cards_) e->begin_media_stage(media_rows(e->media_.get(), base, end, D::hidden));
  // B70_PREFILL_PROFILE=2: every launch timed on each card, by its stage; a card's device span against the time inside
  // its kernels is what it waited (for the other card's rows, its copy engine, the chunk ahead).
  const char* profile = std::getenv("B70_PREFILL_PROFILE");
  if (profile && std::strcmp(profile, "2") == 0)
    for (auto& e : cards_) {
      constexpr uint32_t kEvents = 1u << 18;
      e->profile_pool_ = std::make_unique<l0::EventPool>(e->ctx_, kEvents);
      e->profile_events_.reserve(kEvents);
    }
  const auto start = std::chrono::steady_clock::now();
  // With the prefix cache's hook every chunk ends at a snapshot point or the prompt's end (Engine::prefill's rule).
  std::vector<PrefillChunk> chunks;
  if (block_hook_) {
    for (uint32_t pos = base; pos < end;) {
      const uint32_t rows = prefill_chunk_rows(pos, end - pos, cap, true, kBlock, /*wide_stride=*/true);
      chunks.push_back({pos, rows, lead().desc_.visits});
      pos += rows;
    }
  } else {
    chunks = prefill_chunks(lead().desc_, base, uint32_t(ids.size()), cap, prefill_rows_);
  }
  const auto n = uint32_t(chunks.size());
  std::vector<int> hook_of(n, -1);   // the chunk's mid-prompt snapshot point (a block end or the grid point), by its index
  std::vector<uint32_t> hooked;
  for (uint32_t j = 0; j < n; ++j) {
    const uint32_t at = chunks[j].position + chunks[j].rows;
    if (block_hook_ && at < end && prefill_hook_point(at, end, kBlock)) {
      hook_of[j] = int(hooked.size());
      hooked.push_back(at);
    }
  }
  // Events: ready / sent a crossing and card, then each card's `shadowed` a hook.
  const uint32_t events = 4 * kCrossings * n + 2 * uint32_t(hooked.size());
  Engine& e0 = lead();
  if (!chunk_events_ || chunk_events_->size() < events)
    chunk_events_ = std::make_unique<l0::SyncEventPool>(
        e0.ctx_, std::vector<const l0::Context*>{&cards_[0]->ctx_, &cards_[1]->ctx_}, events);
  auto& pool = *chunk_events_;
  for (uint32_t i = 0; i < events; ++i) pool.host_reset(i);
  const auto ready = [&](uint32_t j, uint32_t c, uint32_t r) { return pool.handle(4 * (kCrossings * j + c) + r); };
  const auto sent = [&](uint32_t j, uint32_t c, uint32_t r) { return pool.handle(4 * (kCrossings * j + c) + 2 + r); };
  const auto shadowed = [&](uint32_t h, uint32_t r) { return 4 * kCrossings * n + 2 * h + r; };
  for (uint32_t r = 0; r < 2; ++r) {
    if (!compute_[r]) compute_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_async(cards_[r]->ctx_));
    if (!copy_[r]) copy_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(cards_[r]->ctx_));
  }
  const auto drain = [&] {   // release every list waiting on an event that will not come
    for (uint32_t i = 0; i < events; ++i) pool.host_signal(i);
    for (uint32_t r = 0; r < 2; ++r) {
      compute_[r]->host_synchronize(prefill_timeout_ns_);
      copy_[r]->host_synchronize(prefill_timeout_ns_);
    }
  };

  // Each chunk's walk on each card, its units recorded so far, the crossing its last unit left.
  struct Lane {
    std::array<Engine::PrefillWalk, 2> walk;
    std::array<Engine::Crossing, 2> crossing{};
    uint32_t units = 0;
    bool done = false;
  };
  std::vector<Lane> lanes;
  lanes.reserve(n);
  for (uint32_t j = 0; j < n; ++j) {
    const bool last = j + 1 == n;
    std::array<Engine::PrefillWalk, 2> walk{
        cards_[0]->prefill_walk(chunks[j], staging[0] + (chunks[j].position - base), last,
                                j % 2 ? cards_[0]->buffers_.prefill_b : cards_[0]->buffers_.prefill),
        cards_[1]->prefill_walk(chunks[j], staging[1] + (chunks[j].position - base), last,
                                j % 2 ? cards_[1]->buffers_.prefill_b : cards_[1]->buffers_.prefill)};
    lanes.push_back({walk});
  }
  uint32_t stored = 0;   // the hooks called
  const auto store = [&] {
    const uint32_t h = stored++;
    if (!pool.host_wait(shadowed(h, 0), prefill_timeout_ns_) || !pool.host_wait(shadowed(h, 1), prefill_timeout_ns_)) {
      drain();
      fail("the prompt chunk ending at " + std::to_string(hooked[h]) + " did not finish");
    }
    shadow_ = int(h % 2);
    shadow_pos_ = hooked[h];
    for (auto& e : cards_) e->committed_ = hooked[h];   // what the hook stores
    overlap_kv_ = true;
    try {
      block_hook_(hooked[h], hooked[h] % kBlock == 0);
    } catch (...) {
      shadow_ = -1;
      overlap_kv_ = false;
      drain();
      broken_ = true;
      throw;
    }
    shadow_ = -1;
    overlap_kv_ = false;
    for (auto& e : cards_) e->committed_ = base;
  };
  // One unit of chunk j on both cards.
  // An all-reduce's row ranges (first, count) card r sums, which are the ones the other card sends it: every row, or
  // on a split chunk the rows the card's glue and commit read (Engine::Crossing::half).
  const auto sum_ranges = [](const Engine::Crossing& x, uint32_t r) -> std::array<std::pair<uint32_t, uint32_t>, 2> {
    if (!x.half) return {{{0, x.rows}, {0, 0}}};
    if (r == 0) return {{{0, x.half}, {x.rows - 3, 3}}};
    return {{{x.half - 3, x.rows - x.half + 3}, {0, 0}}};
  };
  // One unit of chunk j on both cards.
  const auto unit = [&](uint32_t j) {
    Lane& lane = lanes[j];
    const uint32_t u = lane.units++;
    const int hook = hook_of[j];
    // the unit after a visit's experts' all-reduce: that visit's convolution and commit run first
    const int32_t ended = u ? lane.crossing[0].mlp_visit : -1;
    if (hook >= 0 && ended == 0)   // its first shadow copy follows: shadow hook % 2 must be stored
      while (stored + 2 <= uint32_t(hook)) store();
    for (uint32_t r = 0; r < 2; ++r) {
      Engine& e = *cards_[r];
      auto& list = *compute_[r];
      auto& walk = lane.walk[r];
      if (u) {   // crossing u - 1: both cards' rows in; an all-reduce sums them, card 0's first
        const uint32_t c = u - 1;
        const auto& x = lane.crossing[r];
        list.wait_event(sent(j, c, 1 - r));
        list.wait_event(sent(j, c, r));
        if (x.part) {
          const auto* landing = static_cast<const std::byte*>(walk.s->tp_landing->ptr()) +
                                (c % 2) * (walk.s->tp_landing->size() / 2);
          for (const auto& [first, rows] : sum_ranges(x, r)) {
            if (!rows) continue;
            const size_t off = size_t(first) * D::hidden * sizeof(uint16_t);
            const void* mine = packed(*walk.s) + off;
            const void* theirs = landing + off;
            e.launch(list, std::string(k::kTpPrefillGlue), "ink_tp_sum", 128, D::hidden / 128, rows,
                     r == 0 ? mine : theirs, r == 0 ? theirs : mine,
                     static_cast<std::byte*>(x.sum) + size_t(first) * D::hidden * sizeof(float));
          }
        }
      }
      const auto crossing = e.record_prefill_part(list, walk);
      // The visit whose all-reduce this unit began with just ended (its experts' convolution and commit): its state
      // slots into the block end's shadow; after the last unit, the last visit's and the drafter's.
      if (hook >= 0 && ended >= 0) e.record_visit_shadow(list, uint32_t(ended), uint32_t(hook) % 2);
      if (crossing) {
        lane.crossing[r] = *crossing;
        const uint32_t c = u;
        Engine& peer = *cards_[1 - r];
        const auto& theirs = j % 2 ? peer.buffers_.prefill_b : peer.buffers_.prefill;
        if (crossing->part)   // the part's rows to bf16 behind them: what crosses and what this card sums
          e.launch(list, std::string(k::kTpPrefillGlue), "ink_pack", 128, crossing->rows * D::hidden / 128, 1,
                   crossing->part, packed(*walk.s));
        list.barrier_signal(ready(j, c, r));
        copy_[r]->wait_event(ready(j, c, r));
        if (crossing->part) {   // the rows the other card sums, into its landing
          auto* landing = static_cast<std::byte*>(theirs.tp_landing->ptr()) + (c % 2) * (theirs.tp_landing->size() / 2);
          constexpr size_t row = D::hidden * sizeof(uint16_t);
          for (const auto& [first, rows] : sum_ranges(*crossing, 1 - r))
            if (rows) copy_[r]->copy(landing + first * row, packed(*walk.s) + first * row, rows * row);
        } else {   // this card's rows of the glue's output (and their route rows), into the other card's same place
          const PrefillBuffers& mine = *walk.s;
          for (uint32_t i = 0; i < crossing->ranges; ++i) {
            const auto [from, bytes] = crossing->gather[i];
            const auto* p = static_cast<const std::byte*>(from);
            void* to = nullptr;
            for (const auto member : {&PrefillBuffers::inputs, &PrefillBuffers::draft_taps, &PrefillBuffers::routes,
                                      &PrefillBuffers::int8_rows, &PrefillBuffers::int8_scales}) {
              const auto& own = mine.*member;
              const auto* base = own ? static_cast<const std::byte*>(own->ptr()) : nullptr;
              if (base && p >= base && p + bytes <= base + own->size())
                to = static_cast<std::byte*>((theirs.*member)->ptr()) + (p - base);
            }
            contract_assert(to != nullptr);
            copy_[r]->copy(to, from, bytes);
          }
        }
        copy_[r]->barrier_signal(sent(j, c, r));
      } else {
        contract_assert(walk.done);
        if (hook >= 0) {
          e.record_visit_shadow(list, D::visit_count, uint32_t(hook) % 2);
          list.barrier_signal(pool.handle(shadowed(uint32_t(hook), r)));
        }
      }
    }
    lane.done = lane.walk[0].done;
  };
  // The leading chunk and the one behind it; the next chunk takes the leader's lane once the leader is done.
  uint32_t lead_j = 0, lag_j = 1;
  while (lead_j < n) {
    Lane& lead_lane = lanes[lead_j];
    if (!lead_lane.done) unit(lead_j);
    if (lag_j < n) {
      Lane& lag = lanes[lag_j];
      // every visit its next unit reaches committed by the leader first (caches, rings, histories): its own, and on a
      // chunk too short to split its glue rows, past its experts' all-reduce, the next visit too - that unit runs on
      // through the next visit's attention (a split chunk stops at the next visit's gather). A split leader's visit
      // count moves on at that gather, before the visit's keys: a 52-row tail behind an 832-row chunk read the keys
      // and histories of a visit the leader had not written (9,076 ids, the last 52 rows' caches differed)
      const auto& w = lag.walk[0];
      const size_t reach = w.visit + (w.phase == 2 && Engine::tp_split_rows(w.chunk.rows) == 0 ? 1 : 0);
      if (!lag.done && (lead_lane.done || reach < lead_lane.walk[0].visit)) unit(lag_j);
    }
    if (lead_lane.done) {
      lead_j = lag_j;
      lag_j = lag_j + 1;
    }
  }
  while (stored < hooked.size()) store();
  for (uint32_t r = 0; r < 2; ++r)
    if (!compute_[r]->host_synchronize(prefill_timeout_ns_) || !copy_[r]->host_synchronize(prefill_timeout_ns_)) {
      drain();
      fail("the prompt pass did not finish within " + std::to_string(prefill_timeout_ns_ / 1000000) + " ms");
    }
  for (auto& e : cards_)
    if (e->kv_store_) e->kv_store_->host_synchronize();   // the mid-prompt KV stores, beside the chunks after them
  const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  for (uint32_t r = 0; r < 2; ++r)
    if (cards_[r]->profile_pool_)
      cards_[r]->report_profile(
          "tp card " + std::to_string(r) + " prompt profile: " + std::to_string(ids.size()) + " ids", wall);
  for (uint32_t r = 0; r < 2; ++r)
    while (cards_[r]->kernels_.size() > first[r]) cards_[r]->kernels_.pop_back();
  set_position(end, 0);
  prefill_logits_ = true;
  if (lead().ctrl_->out_token[0] != cards_[1]->ctrl_->out_token[0])
    fail("the two cards' first ids differ after the prompt pass");
  if (block_hook_) block_hook_(end, end % kBlock == 0);   // the prompt's end: its first id chosen
  return lead().ctrl_->out_token[0];
}

void TpEngine::prefill_runs(std::span<const Engine::PrefillRunIn> runs, uint32_t pass_cap) {
  auto bad = [](const std::string& what) { throw std::runtime_error("inkling2::TpEngine::prefill_runs: " + what); };
  if (broken_) throw std::runtime_error("Inkling tp: an all-reduce failed earlier in this session; reset first");
  if (runs.empty() || runs.size() > slots()) bad(std::to_string(runs.size()) + " runs");
  if (pass_heads_.size() != slots()) pass_heads_.assign(slots(), PassHead{});
  if (runs.size() == 1) {   // one request: prefill() of its ids (its head in the walk)
    const Engine::PrefillRunIn& r = runs[0];
    select(r.slot);
    const uint32_t first = prefill({r.ids, r.n}, pass_cap != 0 ? std::min(pass_cap, prefill_rows_) : prefill_rows_);
    pass_heads_[r.slot] = r.last ? PassHead{position(), 0, UINT32_MAX, first, true} : PassHead{};
    return;
  }
  if (block_hook_) bad("a block hook is set");
  const uint32_t lane_cap = chunk_rows(prefill_rows_);
  // each run's rows into chunk A in order (the one that does not fit split on the 64-grid), the rest into chunk B
  struct Part {
    size_t k;
    uint32_t pos, rows, row0;
  };
  std::array<std::vector<Part>, 2> parts;
  std::vector<uint32_t> base(runs.size());
  uint32_t fill[2] = {0, 0};
  for (size_t k = 0; k < runs.size(); ++k) {   // every run checked and placed before any takes pages
    const Engine::PrefillRunIn& r = runs[k];
    if (r.n == 0 || r.ids == nullptr || r.slot >= slots()) bad("a run without ids, or of no slot");
    for (size_t j = 0; j < k; ++j)
      if (runs[j].slot == r.slot) bad("slot " + std::to_string(r.slot) + " has two runs");
    select(r.slot);
    if (pending() != 0 || size_t(r.n) > max_len() - position()) bad("slot " + std::to_string(r.slot) + " has no room");
    // TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form
    contract_assert(std::all_of(r.ids, r.ids + r.n, [](uint32_t id) { return id < D::vocab; }));
    base[k] = position();
    uint32_t pos = base[k], left = r.n;
    uint32_t a = std::min(left, (pass_cap != 0 ? std::min(pass_cap, lane_cap) : lane_cap) - fill[0]);
    if (a < left) a = a / 64 * 64;
    if (a) {
      parts[0].push_back({k, pos, a, fill[0]});
      fill[0] += a;
      pos += a;
      left -= a;
    }
    if (left) {
      if (fill[1] + left > lane_cap) bad("the runs do not fit two chunks of " + std::to_string(lane_cap) + " rows");
      parts[1].push_back({k, pos, left, fill[1]});
      fill[1] += left;
    }
  }
  for (size_t k = 0; k < runs.size(); ++k) {
    select(runs[k].slot);
    prepare(base[k] + runs[k].n, "prefill");
    for (auto& e : cards_) e->written_ = std::max(e->written_, base[k] + runs[k].n);
  }
  const uint32_t n = parts[1].empty() ? 1 : 2;
  std::array<uint32_t*, 2> staging{};
  std::array<std::vector<std::vector<Engine::PassRun>>, 2> pass;   // [card][chunk]
  for (uint32_t r = 0; r < 2; ++r) {
    Engine& e = *cards_[r];
    staging[r] = static_cast<uint32_t*>(e.buffers_.prefill.ids->ptr());
    pass[r].resize(n);
  }
  for (uint32_t j = 0; j < n; ++j)
    for (const Part& t : parts[j]) {
      select(runs[t.k].slot);
      for (uint32_t r = 0; r < 2; ++r) {
        std::copy(runs[t.k].ids + (t.pos - base[t.k]), runs[t.k].ids + (t.pos - base[t.k]) + t.rows,
                  staging[r] + j * fill[0] + t.row0);
        pass[r][j].push_back(
            {t.row0, t.rows, t.pos, base[t.k] + runs[t.k].n, cards_[r]->view_, cards_[r]->media_.get()});
      }
    }
  const std::array<size_t, 2> first{cards_[0]->kernels_.size(), cards_[1]->kernels_.size()};
  for (uint32_t r = 0; r < 2; ++r) {
    uint64_t image_rows = 0;
    for (const std::vector<Engine::PassRun>& chunk : pass[r])
      for (const Engine::PassRun& p : chunk)
        image_rows += media_rows(p.media, p.position, p.position + p.rows, D::hidden);
    cards_[r]->begin_media_stage(image_rows);
  }
  const uint32_t events = 4 * kCrossings * n;
  Engine& e0 = lead();
  if (!chunk_events_ || chunk_events_->size() < events)
    chunk_events_ = std::make_unique<l0::SyncEventPool>(
        e0.ctx_, std::vector<const l0::Context*>{&cards_[0]->ctx_, &cards_[1]->ctx_}, events);
  auto& pool = *chunk_events_;
  for (uint32_t i = 0; i < events; ++i) pool.host_reset(i);
  const auto ready = [&](uint32_t j, uint32_t c, uint32_t r) { return pool.handle(4 * (kCrossings * j + c) + r); };
  const auto sent = [&](uint32_t j, uint32_t c, uint32_t r) { return pool.handle(4 * (kCrossings * j + c) + 2 + r); };
  for (uint32_t r = 0; r < 2; ++r) {
    if (!compute_[r]) compute_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_async(cards_[r]->ctx_));
    if (!copy_[r]) copy_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(cards_[r]->ctx_));
  }
  const auto drain = [&] {
    for (uint32_t i = 0; i < events; ++i) pool.host_signal(i);
    for (uint32_t r = 0; r < 2; ++r) {
      compute_[r]->host_synchronize(prefill_timeout_ns_);
      copy_[r]->host_synchronize(prefill_timeout_ns_);
    }
  };
  struct Lane {
    std::array<Engine::PrefillWalk, 2> walk;
    std::array<Engine::Crossing, 2> crossing{};
    uint32_t units = 0;
    bool done = false;
  };
  std::vector<Lane> lanes;
  for (uint32_t j = 0; j < n; ++j) {
    std::array<Engine::PrefillWalk, 2> walk{
        cards_[0]->prefill_walk(PrefillChunk{parts[j][0].pos, fill[j], lead().desc_.visits}, staging[0] + j * fill[0],
                                false, j % 2 ? cards_[0]->buffers_.prefill_b : cards_[0]->buffers_.prefill),
        cards_[1]->prefill_walk(PrefillChunk{parts[j][0].pos, fill[j], lead().desc_.visits}, staging[1] + j * fill[0],
                                false, j % 2 ? cards_[1]->buffers_.prefill_b : cards_[1]->buffers_.prefill)};
    lanes.push_back({walk});
  }
  // a chunk of several runs takes the walk's several-requests form; a chunk of one run is that request's chunk at its
  // own position, read through its buffers (view_ and prefill_end_ while its units record)
  for (uint32_t j = 0; j < n; ++j)
    for (uint32_t r = 0; r < 2; ++r)
      lanes[j].walk[r].runs = pass[r][j];   // one run too: its glue on every row (no split), its own buffers
  const auto unit = [&](uint32_t j) {
    Lane& lane = lanes[j];
    const uint32_t u = lane.units++;
    for (uint32_t r = 0; r < 2; ++r) {
      Engine& e = *cards_[r];
      auto& list = *compute_[r];
      auto& walk = lane.walk[r];
      if (u) {
        const uint32_t c = u - 1;
        const auto& x = lane.crossing[r];
        list.wait_event(sent(j, c, 1 - r));
        list.wait_event(sent(j, c, r));
        if (x.part) {
          const auto* landing = static_cast<const std::byte*>(walk.s->tp_landing->ptr()) +
                                (c % 2) * (walk.s->tp_landing->size() / 2);
          const void* mine = packed(*walk.s);
          const void* theirs = landing;
          e.launch(list, std::string(k::kTpPrefillGlue), "ink_tp_sum", 128, D::hidden / 128, x.rows,
                   r == 0 ? mine : theirs, r == 0 ? theirs : mine, x.sum);
        }
      }
      // a single run's chunk reads its request's buffers (the walk's view_): select it on this card
      const Engine::View saved = e.view_;
      const uint32_t saved_end = e.prefill_end_;
      if (walk.runs.size() == 1) {   // the single-run form reads the selected request's: this run's
        e.view_ = pass[r][j][0].view;
        e.prefill_end_ = pass[r][j][0].end;
      }
      const auto crossing = e.record_prefill_part(list, walk);
      e.view_ = saved;
      e.prefill_end_ = saved_end;
      if (crossing) {
        contract_assert(crossing->part && !crossing->half);   // every row on both cards
        lane.crossing[r] = *crossing;
        const uint32_t c = u;
        Engine& peer = *cards_[1 - r];
        const auto& theirs = j % 2 ? peer.buffers_.prefill_b : peer.buffers_.prefill;
        e.launch(list, std::string(k::kTpPrefillGlue), "ink_pack", 128, crossing->rows * D::hidden / 128, 1,
                 crossing->part, packed(*walk.s));
        list.barrier_signal(ready(j, c, r));
        copy_[r]->wait_event(ready(j, c, r));
        auto* landing = static_cast<std::byte*>(theirs.tp_landing->ptr()) + (c % 2) * (theirs.tp_landing->size() / 2);
        copy_[r]->copy(landing, packed(*walk.s), size_t(crossing->rows) * D::hidden * sizeof(uint16_t));
        copy_[r]->barrier_signal(sent(j, c, r));
      } else {
        contract_assert(walk.done);
      }
    }
    lane.done = lane.walk[0].done;
  };
  uint32_t lead_j = 0, lag_j = 1;
  while (lead_j < n) {
    Lane& lead_lane = lanes[lead_j];
    if (!lead_lane.done) unit(lead_j);
    if (lag_j < n) {
      Lane& lag = lanes[lag_j];
      if (!lag.done && (lead_lane.done || lag.walk[0].visit < lead_lane.walk[0].visit)) unit(lag_j);
    }
    if (lead_lane.done) {
      lead_j = lag_j;
      lag_j = lag_j + 1;
    }
  }
  for (uint32_t r = 0; r < 2; ++r)
    if (!compute_[r]->host_synchronize(prefill_timeout_ns_) || !copy_[r]->host_synchronize(prefill_timeout_ns_)) {
      drain();
      fail("the prompt pass did not finish within " + std::to_string(prefill_timeout_ns_ / 1000000) + " ms");
    }
  for (uint32_t r = 0; r < 2; ++r)
    while (cards_[r]->kernels_.size() > first[r]) cards_[r]->kernels_.pop_back();
  // each request at its end; an ending request's head row (its last part's chunk and row)
  for (size_t k = 0; k < runs.size(); ++k) {
    select(runs[k].slot);
    const uint32_t end = base[k] + runs[k].n;
    set_position(end, 0);
    for (auto& e : cards_) e->ctrl_->pos = end;
    prefill_logits_ = false;
    PassHead h{};
    for (uint32_t j = 0; j < n; ++j)
      for (const Part& t : parts[j])
        if (t.k == k) h = PassHead{end, j, t.row0 + t.rows - 1, 0, false};
    pass_heads_[runs[k].slot] = runs[k].last ? h : PassHead{};
  }
}

uint32_t TpEngine::prefill_head(uint32_t slot) {
  PassHead h = pass_heads_.at(slot);
  pass_heads_[slot] = PassHead{};
  select(slot);
  if (h.walked) return h.first;
  if (h.row == UINT32_MAX)
    throw std::logic_error("inkling2::TpEngine::prefill_head: slot " + std::to_string(slot) +
                           " has no ending run from the last prefill_runs");
  for (auto& e : cards_) e->head_from_row(h.chunk % 2 ? e->buffers_.prefill_b : e->buffers_.prefill, h.row, h.end);
  set_position(h.end, 0);
  for (auto& e : cards_) e->ctrl_->pos = h.end;
  prefill_logits_ = true;
  if (lead().ctrl_->out_token[0] != cards_[1]->ctrl_->out_token[0])
    fail("the two cards' first ids differ after the prompt pass");
  return lead().ctrl_->out_token[0];
}

}  // namespace runtime::inkling2
