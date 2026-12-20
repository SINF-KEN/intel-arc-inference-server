// DFlash 2 beside several Qwen3.8-Flash-Next or Qwen4-35B-A3B requests on the KV page pool (tp, and one card for
// Qwen4-35B-A3B; two requests): each request
// drafts with its own drafter session (its ring, taps, control block and lists; the weights and scratch shared), so a
// request's greedy rounds beside the other's - interleaved on one thread, and in flight on two threads - are bitwise
// its rounds alone: the same ids AND the same drafts a round (greedy verify keeps the ids whatever the drafts are, so
// the drafts are what shows a session's ring or taps written by the other request). Request 1 starts from a snapshot
// of request 0's (the prefix cache's hit: the state and the drafter's ring moved between sessions), restored while
// request 0 decodes. A round of request 0 held across request 1's calls (b70-serve's lone round, its commit deferred to
// the request's next call: request 0 drafts and verifies, request 1 prefills its prompt and replays its last id, the
// split-last one-row verify, then request 0 commits and goes on) is its rounds alone too: its commit's inputs (the
// pending GDN rows, the wide form's commit list, the drafter session's taps) are its own. The drafter's sessions take the plan's bytes (dflash_seqs_bytes). One card (and tp beside
// Qwen4-35B-A3B's drafter: a list a card over row cards of their own) also runs b70-serve's step of several requests (Qwen4ExpEngine / Qwen4ExpTpEngine::build_rows): both requests' blocks in one batched draft
// (draft_tap_rows), one verify over their rows (verify_rows), each commit, at K 3 (4 rows each, their 8-row list) and at two requests'
// deepest K 7 (8 rows each); each request's ids are its ids alone at that K (the drafts may differ: the batched
// draft's attention sums in another order), and its state saved after the row steps (the flush of its pending rows)
// its state alone (one card and tp: a row's bits do not depend on the list that computes it). With seqs:N (N > 2,
// two cards up to 8: past 4 the drafter's lists and the row lists two groups of requests) a step of all N requests, each its own prompt, at K 3 against each
// alone the same way; then three of them with the middle one at the deepest K (8 rows, the other two 4) against each
// alone at its K; on tp with two groups, requests of both groups in one step (the 32-row list) at K 3 against each
// alone, and a request idle through those steps alone against itself alone.
// With seqs:N (N > 2) all N prompts - short completions beside long tool-call conversations - in one prefill_runs
// call as b70-serve packs a burst (tp: passes of the scratch's rows, the run that crosses a pass cut on the 64-position
// grid), each head after it: each request's state after its head and its rounds bitwise itself alone.
// Then twelve rounds of all N on the row lists as b70-serve runs them (each commit of the ids a request kept deferred to
// the next round; K 3, and K mixed 0..7), every kept logits row against the plain steps alone over the same ids.
// Request 0's rounds alone keep at least floor=PCT % of their drafts (greedy ids stay right whatever the drafter
// drafts, so only its acceptance shows a broken one).
//   qwen4exp_dflash_seqs_test <checkpoint> <drafter> <prompt.ids> one|tp [weights-cache-dir] [seqs:N] [floor=PCT]
// The real checkpoint and drafter (the drafter taps target layers 5..45, so no synthetic checkpoint carries it), planned
// and loaded as b70-serve does (cli::qwen4exp::settle with the drafter, max_len 16384, --host-experts gpu). One card
// runs Qwen4ExpEngine (Flash-Next does not fit one card, Qwen4-35B-A3B does). SKIP 77 without
// the files.
#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "check.h"
#include "cli/hardware_gate.h"
#include "cli/qwen4exp_decode.h"
#include "cli/qwen4exp_dflash.h"
#include "loader/flash_next_dflash.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/qwen4exp_rig.h"

namespace {
namespace rq = runtime::qwen4exp;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kRounds = 24;

// a request's run: every id it generated, and every round's drafts
struct Run {
  Ids ids, drafts;
};

// a greedy round at the deepest K (or `kk`): draft, verify, the accepted prefix, the deferred commit (b70-serve's
// adapter's order)
template <class E>
void round(E& e, Run& run, uint32_t kk = 0) {
  const uint32_t k = std::min({e.max_draft(), e.max_verify_k(), kk ? kk : e.max_draft()});
  const runtime::dflash::DFlashDraftOut& o = e.draft_tap(k, 0.0f, 0);
  e.verify(k);
  const uint32_t* v = e.verify_ids();
  run.drafts.insert(run.drafts.end(), o.ids, o.ids + k);
  uint32_t j = 0;
  while (j < k && o.ids[j] == v[j]) ++j;
  run.ids.insert(run.ids.end(), v, v + j + 1);
  e.commit(j, v[j], true);
}

template <class E>
void rounds(E& e, Run& run, uint32_t kk = 0) {
  run.ids.push_back(e.pending());
  for (uint32_t i = 0; i < kRounds; ++i) round(e, run, kk);
}

// a step of the requests on the row lists (b70-serve's several-request step): one batched draft, one verify over
// their rows, each request's accepted prefix and deferred commit; run r is request slots[r] (r with no slots), drafting
// ks[r]
template <class E>
void rows_round(E& e, Run* run, const std::vector<uint32_t>& ks, const std::vector<uint32_t>& slots = {}) {
  const uint32_t n = uint32_t(ks.size());
  const auto slot = [&](uint32_t r) { return slots.empty() ? r : slots[r]; };
  std::vector<typename E::DraftRun> d;
  std::vector<typename E::Run> v;
  for (uint32_t r = 0; r < n; ++r) {
    d.push_back({slot(r), ks[r], 0.0f, 0});
    v.push_back({slot(r), ks[r]});
  }
  e.draft_tap_rows(d);
  std::vector<Ids> drafts(n);
  for (uint32_t r = 0; r < n; ++r) drafts[r].assign(e.tap_readback(slot(r)).ids, e.tap_readback(slot(r)).ids + ks[r]);
  e.verify_rows(v);
  const uint32_t* x = e.rows_ids();
  std::vector<std::pair<uint32_t, uint32_t>> kept(n);   // each request's accepted drafts and next id
  for (uint32_t r = 0; r < n; ++r) {
    uint32_t j = 0;
    while (j < ks[r] && drafts[r][j] == x[j]) ++j;
    run[r].drafts.insert(run[r].drafts.end(), drafts[r].begin(), drafts[r].end());
    run[r].ids.insert(run[r].ids.end(), x, x + j + 1);
    kept[r] = {j, x[j]};
    x += ks[r] + 1;
  }
  for (uint32_t r = 0; r < n; ++r) {
    e.select(slot(r));
    e.commit(kept[r].first, kept[r].second, true);
  }
}

struct Snapshot {
  uint32_t at = 0;
  std::vector<uint8_t> state, kv;
};

// request 1's start: the snapshot (request 0's), then the rest of its prompt
template <class E>
void restore(E& e, const Snapshot& s, const Ids& prompt) {
  e.load_kv(0, s.at, s.kv.data());
  e.load_state(s.state.data(), s.at);
  e.prefill(Ids(prompt.begin() + s.at, prompt.end()));
}

const char* differs(const Run& a, const Run& b) {
  return a.ids != b.ids ? "ids" : a.drafts != b.drafts ? "drafts" : nullptr;
}

// the row lists' step's requests against each alone at K `k`: the number that differ
int compare(const Run* rows, const Run* alone_k, uint32_t requests, uint32_t k) {
  int bad = 0;
  for (uint32_t r = 0; r < requests; ++r) {
    const size_t n = std::min(rows[r].ids.size(), alone_k[r].ids.size());
    const bool same = std::equal(rows[r].ids.begin(), rows[r].ids.begin() + n, alone_k[r].ids.begin());
    size_t kept = 0;
    for (size_t i = 0; i < rows[r].drafts.size() && i < alone_k[r].drafts.size(); ++i)
      kept += rows[r].drafts[i] == alone_k[r].drafts[i];
    std::printf("dflash seqs: request %u of %u in the row lists' step (K %u, %zu ids, %zu alone): %s; drafts the same "
                "as alone %zu of %zu\n",
                r, requests, k, rows[r].ids.size(), alone_k[r].ids.size(),
                same && n > kRounds ? "its ids alone" : "DIFFERS from its ids alone", kept, rows[r].drafts.size());
    if (!same || n <= kRounds) {
      std::fprintf(stderr, "dflash seqs: request %u in the row lists' step at K %u: its ids differ from alone\n", r, k);
      ++bad;
    }
  }
  return bad;
}

// One step of the requests on the row lists (request slots[r] from prompts[r], drafting ks[r]) against the plain step:
// each request's k + 1 logits rows bitwise its one-row verifies alone over the same ids (teacher-forced: row j's id
// the step's draft j - 1, so a row's inputs are the step's whatever the argmaxes). The number of requests that differ.
template <class E>
int row_logits(E& e, const std::vector<Ids>& prompts, const std::vector<uint32_t>& ks,
               const std::vector<uint32_t>& slots, const char* what) {
  const uint32_t n = uint32_t(ks.size()), V = e.model().desc.vocab;
  std::vector<typename E::DraftRun> d;
  std::vector<typename E::Run> v;
  std::vector<uint32_t> pend(n);
  uint32_t total = 0;
  for (uint32_t r = 0; r < n; ++r) {
    e.select(slots[r]);
    e.reset();
    e.prefill(prompts[r]);
    pend[r] = e.pending();
    if (ks[r] > 0) d.push_back({slots[r], ks[r], 0.0f, 0});   // a K 0 run verifies its pending id alone, no draft
    v.push_back({slots[r], ks[r]});
    total += ks[r] + 1;
  }
  if (!d.empty()) e.draft_tap_rows(d);
  std::vector<Ids> drafts(n);
  for (uint32_t r = 0; r < n; ++r)
    if (ks[r] > 0) drafts[r].assign(e.tap_readback(slots[r]).ids, e.tap_readback(slots[r]).ids + ks[r]);
  e.verify_rows(v);
  std::vector<float> rows(size_t(total) * V);
  for (uint32_t r = 0, r0 = 0; r < n; r0 += ks[r] + 1, ++r) e.read_rows_logits_into(rows.data() + size_t(r0) * V, r0, ks[r] + 1);
  for (uint32_t r = 0; r < n; ++r) {
    e.select(slots[r]);
    e.reset();
  }
  int bad = 0;
  std::vector<float> one(V);
  for (uint32_t r = 0, r0 = 0; r < n; r0 += ks[r] + 1, ++r) {
    e.select(slots[r]);
    e.prefill(prompts[r]);
    CHECK_EQ(e.pending(), pend[r]);
    int first = -1;
    double worst = 0;
    for (uint32_t j = 0; j <= ks[r]; ++j) {
      e.verify(0);
      e.read_logits_into(one.data(), 1);
      const float* g = rows.data() + size_t(r0 + j) * V;
      for (uint32_t i = 0; i < V; ++i) worst = std::max(worst, double(std::fabs(one[i] - g[i])));
      if (first < 0 && std::memcmp(one.data(), g, size_t(V) * 4) != 0) first = int(j);
      e.commit(0, j < ks[r] ? drafts[r][j] : e.verify_ids()[0]);
    }
    e.reset();
    std::printf("dflash seqs: %s: request %u (slot %u, K %u): its %u logits rows %s the plain steps alone%s\n", what, r,
                slots[r], ks[r], ks[r] + 1, first < 0 ? "bitwise" : "DIFFER from",
                first < 0 ? "" : (" from row " + std::to_string(first) + ", max |diff| " + std::to_string(worst)).c_str());
    if (first >= 0) ++bad;
  }
  return bad;
}

// `rounds` greedy rounds of the requests on the row lists as b70-serve runs them (their drafts in one batched pass,
// one verify over their rows, each request's commit of the ids it kept deferred to the next round's start), K by
// round and request from `ks` (cut to the request's group's rows), against plain steps alone over each request's kept
// ids: every logits row a round kept bitwise the plain step's at its position. The number of requests that differ.
template <class E>
int rounds_logits(E& e, const std::vector<Ids>& prompts, const std::vector<uint32_t>& slots, uint32_t rounds,
                  const std::vector<uint32_t>& ks, const char* what) {
  const uint32_t n = uint32_t(slots.size()), V = e.model().desc.vocab;
  std::vector<Ids> kept(n);                    // each request's ids from its pending id on
  std::vector<std::vector<float>> lg(n);       // ... the logits row at each kept id's position
  std::vector<std::pair<uint32_t, uint32_t>> held(n, {0, 0});
  bool holding = false;
  for (uint32_t r = 0; r < n; ++r) {
    e.select(slots[r]);
    e.reset();
    e.prefill(prompts[r]);
    kept[r].push_back(e.pending());
  }
  std::vector<float> rows;
  for (uint32_t round = 0; round < rounds; ++round) {
    if (holding)
      for (uint32_t r = 0; r < n; ++r) {
        e.select(slots[r]);
        e.commit(held[r].first, held[r].second, true);
      }
    std::vector<typename E::DraftRun> d;
    std::vector<typename E::Run> v;
    std::vector<uint32_t> k(n);
    uint32_t total = 0;
    for (uint32_t r = 0; r < n; ++r) {
      uint32_t kmax = e.rows_max_k(n);
      if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>) kmax = e.run_max_k(slots, slots[r]);
      k[r] = std::min(ks[(round + r) % ks.size()], kmax);
      if (k[r] > 0) d.push_back({slots[r], k[r], 0.0f, 0});
      v.push_back({slots[r], k[r]});
      total += k[r] + 1;
    }
    if (!d.empty()) e.draft_tap_rows(d);
    std::vector<Ids> drafts(n);
    for (uint32_t r = 0; r < n; ++r) {
      if (k[r] == 0) continue;
      const auto& o = e.tap_readback(slots[r]);
      drafts[r].assign(o.ids, o.ids + k[r]);
    }
    e.verify_rows(v);
    rows.resize(size_t(total) * V);
    const uint32_t* ids = e.rows_ids();
    for (uint32_t r = 0, r0 = 0; r < n; r0 += k[r] + 1, ++r) {
      e.read_rows_logits_into(rows.data() + size_t(r0) * V, r0, k[r] + 1);
      uint32_t j = 0;
      while (j < k[r] && drafts[r][j] == ids[r0 + j]) ++j;
      for (uint32_t t = 0; t <= j; ++t) {
        lg[r].insert(lg[r].end(), rows.begin() + std::ptrdiff_t(size_t(r0 + t) * V),
                     rows.begin() + std::ptrdiff_t(size_t(r0 + t + 1) * V));
        kept[r].push_back(t < j ? drafts[r][t] : ids[r0 + j]);
      }
      held[r] = {j, ids[r0 + j]};
    }
    holding = true;
  }
  for (uint32_t r = 0; r < n; ++r) {
    e.select(slots[r]);
    e.commit(held[r].first, held[r].second, true);
    e.reset();
  }
  int bad = 0;
  std::vector<float> one(V);
  for (uint32_t r = 0; r < n; ++r) {
    e.select(slots[r]);
    e.prefill(prompts[r]);
    CHECK_EQ(e.pending(), kept[r][0]);
    const uint32_t m = uint32_t(lg[r].size() / V);
    int first = -1;
    for (uint32_t t = 0; t < m && first < 0; ++t) {
      e.verify(0);
      e.read_logits_into(one.data(), 1);
      if (std::memcmp(one.data(), lg[r].data() + size_t(t) * V, size_t(V) * 4) != 0) first = int(t);
      e.commit(0, kept[r][t + 1]);
    }
    e.reset();
    std::printf("dflash seqs: %s: request %u (slot %u): %u rounds, %u kept rows %s the plain steps alone%s\n", what, r,
                slots[r], rounds, m, first < 0 ? "bitwise" : "DIFFER from",
                first < 0 ? "" : (" from kept row " + std::to_string(first)).c_str());
    if (first >= 0) ++bad;
  }
  return bad;
}

template <class E>
int run(E& e, runtime::dflash::DFlashDrafter& d, const model::DFlashDesc& dd, loader::DraftFormat f, const Ids& base,
        double floor) {
  int bad = 0;
  const size_t more = d.buffers().bytes() - d.buffers().sz.total();
  const size_t plan = rq::dflash_seqs_bytes(dd, e.model().desc.hidden, e.model().desc.vocab, e.max_len(), f, e.seqs());
  std::printf("dflash seqs: the drafter's further sessions %zu B, planned %zu B\n", more, plan);
  if (more != plan) {
    std::fprintf(stderr, "dflash seqs: the drafter's sessions are not their plan\n");
    ++bad;
  }
  const Ids p0(base.begin(), base.begin() + 1500);
  const Ids p1(base.end() - 3000, base.end());
  Snapshot s;
  s.at = E::kBlock;
  e.select(0);
  e.reset();
  e.prefill(Ids(p1.begin(), p1.begin() + s.at));
  s.state.resize(e.state_bytes());
  s.kv.resize(e.kv_bytes(s.at));
  e.save_state(s.state.data());
  e.save_kv(0, s.at, s.kv.data());
  const auto start = [&](uint32_t r) {
    if (r == 0)
      e.prefill(p0);
    else
      restore(e, s, p1);
  };
  const auto reset_both = [&] {
    for (uint32_t r = 0; r < 2; ++r) {
      e.select(r);
      e.reset();
    }
  };
  Run alone[2], both[2], flight[2];
  reset_both();
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    start(r);
    rounds(e, alone[r]);
    e.reset();
  }
  // interleaved on one thread: a round of each in turn
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    start(r);
    both[r].ids.push_back(e.pending());
  }
  for (uint32_t i = 0; i < kRounds; ++i)
    for (uint32_t r = 0; r < 2; ++r) {
      e.select(r);
      round(e, both[r]);
    }
  reset_both();
  // in flight: each on its own thread, request 1 restoring and prefilling while request 0 decodes
  {
    std::exception_ptr err[2];
    std::barrier go(2);
    std::vector<std::thread> th;
    for (uint32_t r = 0; r < 2; ++r)
      th.emplace_back([&, r] {
        try {
          e.bind(r);
          if (r == 0) start(0);
          go.arrive_and_wait();
          if (r == 1) start(1);
          rounds(e, flight[r]);
        } catch (...) {
          err[r] = std::current_exception();
          go.arrive_and_drop();
        }
      });
    for (std::thread& t : th) t.join();
    for (const std::exception_ptr& x : err)
      if (x) std::rethrow_exception(x);
  }
  reset_both();
  // held: request 0's round held across request 1's calls (b70-serve's lone round: its commit waits in the request's
  // adapter until the request's next call) - request 0 drafts and verifies, request 1 prefills its prompt to its last
  // id and replays that id (the prefix cache's split-last: a one-row verify on its own lists and drafter session), then
  // request 0 commits and goes on
  Run held;
  {
    e.select(0);
    start(0);
    held.ids.push_back(e.pending());
    const uint32_t k = std::min(e.max_draft(), e.max_verify_k());
    const runtime::dflash::DFlashDraftOut& o = e.draft_tap(k, 0.0f, 0);
    const Ids dr(o.ids, o.ids + k);
    e.verify(k);
    const Ids v(e.verify_ids(), e.verify_ids() + k + 1);
    e.select(1);
    e.prefill(Ids(p1.begin(), p1.end() - 1));
    e.ingest({p1.back()});
    e.select(0);
    uint32_t j = 0;
    while (j < k && dr[j] == v[j]) ++j;
    held.drafts.insert(held.drafts.end(), dr.begin(), dr.end());
    held.ids.insert(held.ids.end(), v.begin(), v.begin() + j + 1);
    e.commit(j, v[j], true);
    for (uint32_t i = 1; i < kRounds; ++i) round(e, held);
  }
  reset_both();
  e.select(0);
  {
    const char* w = differs(held, alone[0]);
    std::printf("dflash seqs: request 0's round held across request 1's prompt and split-last replay: %s\n",
                w ? "DIFFERS from itself alone" : "bitwise itself alone");
    if (w) {
      std::fprintf(stderr, "dflash seqs: request 0's round held across request 1's calls: its %s differ\n", w);
      ++bad;
    }
  }
  for (uint32_t r = 0; r < 2; ++r) {
    // the drafts kept: every round adds its kept drafts and one id more, after the pending id
    const double kept = 100.0 * double(alone[r].ids.size() - 1 - kRounds) / double(alone[r].drafts.size());
    std::printf("dflash seqs: request %u (%zu ids, %zu drafts alone, %.1f%% kept)\n", r, alone[r].ids.size(),
                alone[r].drafts.size(), kept);
    if (r == 0 && kept < floor) {
      std::fprintf(stderr, "dflash seqs: request 0 keeps %.1f%% of its drafts, under the floor of %.1f%%\n", kept,
                   floor);
      ++bad;
    }
    for (const auto& [what, x] : {std::pair{"interleaved with the other", &both[r]},
                                  std::pair{"in flight beside the other", &flight[r]}}) {
      const char* w = differs(*x, alone[r]);
      std::printf("dflash seqs: request %u %s: %s\n", r, what, w ? "DIFFERS from itself alone" : "bitwise itself alone");
      if (w) {
        std::fprintf(stderr, "dflash seqs: request %u %s: its %s differ\n", r, what, w);
        ++bad;
      }
    }
  }
  // both requests' prompts in one prompt pass (prefill_runs), each head after it: each request bitwise itself alone
  // (its prompt prefilled alone, at one chunk), its drafts too - the drafter's taps of its rows into its own ring
  {
    const uint32_t L = 1500;
    const auto prompt = [&](uint32_t r) { return Ids(base.begin() + r * 256, base.begin() + r * 256 + L); };
    if (2 * L > e.model().pf_rows) {
      std::printf("dflash seqs: the prompt pass needs %u rows a pass, the scratch has %u: not run\n", 2 * L,
                  e.model().pf_rows);
    } else {
      Run alone_p[2], pass[2];
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        e.reset();
        e.prefill(prompt(r));
        rounds(e, alone_p[r]);
        e.reset();
      }
      const Ids p[2] = {prompt(0), prompt(1)};
      std::vector<typename E::PrefillRunIn> in;
      for (uint32_t r = 0; r < 2; ++r) in.push_back({r, p[r].data(), L, true});
      e.prefill_runs(in);
      for (uint32_t r = 0; r < 2; ++r) e.prefill_head(r);
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        rounds(e, pass[r]);
      }
      reset_both();
      e.select(0);
      for (uint32_t r = 0; r < 2; ++r) {
        const char* w = differs(pass[r], alone_p[r]);
        std::printf("dflash seqs: request %u's prompt in one pass with the other's: %s\n", r,
                    w ? "DIFFERS from itself alone" : "bitwise itself alone");
        if (w) {
          std::fprintf(stderr, "dflash seqs: request %u's prompt in one pass: its %s differ\n", r, w);
          ++bad;
        }
      }
    }
  }
  // all N requests' prompts in one call as b70-serve packs a burst (prefill_runs; on tp passes of the scratch's rows,
  // a run that crosses from one pass to the next cut on the 64-position grid), each head after it: short completions
  // beside long tool-call conversations, the lengths cut to the room the scheduler leaves and to each request's share
  // of the KV page pool (less its rounds' ids). Each request's state after its head, and its rounds, bitwise itself
  // alone (its prompt prefilled alone, in prefill()'s own chunks)
  if (e.seqs() > 2) {
    constexpr bool tp = std::is_same_v<E, rq::Qwen4ExpTpEngine>;
    const uint32_t n = e.seqs(), cap = e.model().pf_rows, passes = tp ? rq::kTpPfChunks : 1;
    const uint32_t room = passes * cap - (passes - 1) * rq::kGdnChunk;
    const uint32_t most = e.kv_pool_pages() ? e.kv_pool_pages() / n * runtime::kKvPage - 256 : UINT32_MAX;
    constexpr uint32_t kLens[8] = {45, 2100, 60, 1700, 2500, 50, 1300, 2300};
    uint64_t sum = 0;
    for (uint32_t r = 0; r < n; ++r) sum += kLens[r % 8];
    std::vector<Ids> ps(n);
    for (uint32_t r = 0; r < n; ++r) {
      const uint32_t L = std::clamp<uint32_t>(
          uint32_t(sum > room ? kLens[r % 8] * uint64_t(room) / sum : kLens[r % 8]), 1, most);
      const size_t at = size_t(r) * 256 % (base.size() - L);
      ps[r].assign(base.begin() + std::ptrdiff_t(at), base.begin() + std::ptrdiff_t(at + L));
    }
    std::vector<typename E::PrefillRunIn> in;
    uint32_t total = 0;
    for (uint32_t r = 0; r < n; ++r) {
      in.push_back({r, ps[r].data(), uint32_t(ps[r].size()), true});
      total += uint32_t(ps[r].size());
    }
    uint32_t n_pass = 1, crossed = 0;
    if constexpr (tp) {
      std::vector<rq::TpPassRun> tr;
      for (uint32_t r = 0; r < n; ++r) tr.push_back({0, uint32_t(ps[r].size()), 0});
      const auto pp = rq::tp_pass_parts(tr, cap, passes);
      n_pass = uint32_t(pp.size());
      for (const auto& pass : pp)
        for (const rq::TpPassPart& t : pass) crossed += t.pos != 0;
    }
    std::vector<std::vector<uint8_t>> st_alone(n);
    std::vector<Run> alone_b(n), pass_b(n);
    for (uint32_t r = 0; r < n; ++r) {
      e.select(r);
      e.reset();
      e.prefill(ps[r]);
      st_alone[r].resize(e.state_bytes());
      e.save_state(st_alone[r].data());
      rounds(e, alone_b[r]);
      e.reset();
    }
    e.prefill_runs(in);
    for (uint32_t r = 0; r < n; ++r) e.prefill_head(r);
    std::vector<uint8_t> st(e.state_bytes());
    std::vector<size_t> st_first(n, SIZE_MAX);
    for (uint32_t r = 0; r < n; ++r) {
      e.select(r);
      e.save_state(st.data());
      const auto m = std::mismatch(st.begin(), st.end(), st_alone[r].begin());
      if (m.first != st.end()) st_first[r] = size_t(m.first - st.begin());
      rounds(e, pass_b[r]);
    }
    for (uint32_t r = 0; r < n; ++r) {
      e.select(r);
      e.reset();
    }
    e.select(0);
    std::printf("dflash seqs: all %u prompts in one call (%u rows, %u pass(es) of %u rows, %u run(s) crossing a pass)\n",
                n, total, n_pass, cap, crossed);
    const size_t ring_at = st.size() - d.ring_bytes();
    for (uint32_t r = 0; r < n; ++r) {
      const char* w = differs(pass_b[r], alone_b[r]);
      const std::string where = st_first[r] == SIZE_MAX ? "bitwise"
                                : "DIFFERS from byte " + std::to_string(st_first[r]) + " of " +
                                      std::to_string(st.size()) + (st_first[r] >= ring_at ? " (the drafter's ring)" : "");
      std::printf("dflash seqs: request %u (%zu ids) in the call of all: state after its head %s its state alone; its "
                  "rounds %s\n", r, ps[r].size(), where.c_str(), w ? "DIFFER from itself alone" : "bitwise itself alone");
      if (w || st_first[r] != SIZE_MAX) {
        std::fprintf(stderr, "dflash seqs: request %u's prompt in the call of all differs from alone\n", r);
        ++bad;
      }
    }
  }
  if (e.rows_built()) {   // the step of several requests against each alone at the row lists' K
    // A request can skip drafting for consecutive shared verifies. Its committed taps must still
    // reach the ring before the next verify overwrites them.
    std::vector<uint8_t> state(e.state_bytes()), ring[2];
    for (const bool defer : {false, true}) {
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        start(r);
      }
      for (uint32_t i = 0; i < 2; ++i) {
        e.verify_rows({{0, 0}, {1, 0}});
        for (uint32_t r = 0; r < 2; ++r) {
          e.select(r);
          e.commit(0, e.rows_ids()[r], defer);
        }
      }
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        e.save_state(state.data());
        const auto first = state.end() - d.ring_bytes();
        if (!defer) {
          ring[r].assign(first, state.end());
        } else if (!std::equal(first, state.end(), ring[r].begin())) {
          std::fprintf(stderr, "dflash seqs: request %u lost committed rows when it skipped drafting\n", r);
          ++bad;
        }
      }
      reset_both();
      e.select(0);
    }
    for (const uint32_t k : {3u, e.rows_max_k(2)}) {
      Run alone_k[2], rows[2];
      std::vector<uint8_t> alone_state[2];
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        start(r);
        rounds(e, alone_k[r], k);
        alone_state[r].resize(e.state_bytes());
        e.save_state(alone_state[r].data());
        e.reset();
      }
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        start(r);
        rows[r].ids.push_back(e.pending());
      }
      for (uint32_t i = 0; i < kRounds; ++i) rows_round(e, rows, {k, k});
      // each request's state after the row steps (the flush replays its pending rows) against its state alone
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        e.save_state(state.data());
        const bool same = state == alone_state[r];
        std::printf("dflash seqs: request %u's state after the row lists' step at K %u: %s\n", r, k,
                    same ? "bitwise its state alone" : "DIFFERS from its state alone");
        if (!same) {
          std::fprintf(stderr, "dflash seqs: request %u's state after the row lists' step at K %u differs\n", r, k);
          ++bad;
        }
      }
      reset_both();
      e.select(0);
      bad += compare(rows, alone_k, 2, k);
    }
    // all N requests in one step at K 3, each its own prompt
    const uint32_t n = e.seqs();
    if (n > 2) {
      const auto prompt = [&](uint32_t r) { return Ids(base.begin() + r * 256, base.begin() + r * 256 + 1500); };
      // each row list's rows against the plain steps alone, logits bitwise: all N at K 3, two at K 3 and at their
      // deepest K, three with the middle one at its deepest
      {
        std::vector<Ids> ps;
        std::vector<uint32_t> all(n);
        for (uint32_t r = 0; r < n; ++r) {
          ps.push_back(prompt(r));
          all[r] = r;
        }
        bad += row_logits(e, ps, std::vector<uint32_t>(n, 3), all, "all at K 3");
        bad += row_logits(e, {ps[0], ps[1]}, {3, 3}, {0, 1}, "two at K 3");
        bad += row_logits(e, {ps[0], ps[1]}, {e.rows_max_k(2), e.rows_max_k(2)}, {0, 1}, "two at their deepest K");
        bad += row_logits(e, {ps[0], ps[1], ps[2]}, {3, e.rows_max_k(3), 3}, {0, 1, 2}, "three, one at its deepest K");
        if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>)
          if (rq::rows_group1(n) != 0)
            bad += row_logits(e, {ps[1], ps[3], ps[n - 1]}, {3, 3, 3}, {1, 3, n - 1}, "both groups, the 32-row list");
        // the served deal's mixes (each request's K by its drafts' kept odds, down to its pending id alone) and
        // requests at different depths
        std::vector<Ids> deep;
        std::vector<uint32_t> mixed(n);
        for (uint32_t r = 0; r < n; ++r) {
          deep.push_back(Ids(base.begin() + r * 256, base.begin() + r * 256 + 700 + r * 190));   // within a page each
          mixed[r] = (r * 3 + 1) % 4;
        }
        bad += row_logits(e, ps, mixed, all, "all, K mixed 0..3");
        bad += row_logits(e, deep, mixed, all, "all at their own depths, K mixed 0..3");
        bad += row_logits(e, deep, std::vector<uint32_t>(n, 0), all, "all at K 0");
        if (n >= 4) bad += row_logits(e, {deep[0], deep[1], deep[2], deep[3]}, {0, 2, 3, 1}, {0, 1, 2, 3}, "four, K mixed");
        bad += row_logits(e, {deep[0], deep[1]}, {e.rows_max_k(2), 0}, {0, 1}, "two, one at K 0");
        bad += row_logits(e, {deep[0], deep[1]}, {5, 2}, {0, 1}, "two at K 5 and 2");
        bad += row_logits(e, {deep[0], deep[1], deep[2]}, {0, e.rows_max_k(3), 1}, {0, 1, 2}, "three, K 0 / deepest / 1");
        bad += rounds_logits(e, ps, all, 12, {3, 3, 0, 2, 3, 1, 7}, "all, 12 rounds, K mixed");
        bad += rounds_logits(e, ps, all, 12, {3}, "all, 12 rounds at K 3");
      }
      std::vector<Run> alone_n(n), rows_n(n);
      for (uint32_t r = 0; r < n; ++r) {
        e.select(r);
        e.reset();
        e.prefill(prompt(r));
        rounds(e, alone_n[r], 3);
        e.reset();
      }
      for (uint32_t r = 0; r < n; ++r) {
        e.select(r);
        e.prefill(prompt(r));
        rows_n[r].ids.push_back(e.pending());
      }
      for (uint32_t i = 0; i < kRounds; ++i) rows_round(e, rows_n.data(), std::vector<uint32_t>(n, 3));
      for (uint32_t r = 0; r < n; ++r) {
        e.select(r);
        e.reset();
      }
      e.select(0);
      bad += compare(rows_n.data(), alone_n.data(), n, 3);
      // three requests: request 1 at its deepest K (8 rows), 0 and 2 at K 3 (4 rows) - each against itself alone at
      // its K (the 3-request list with one 8-row run, rows_max_k(3))
      if (n >= 3 && e.rows_max_k(3) > rq::kMaxDraft) {
        const uint32_t kw = e.rows_max_k(3);
        Run wide_alone, rows3[3];
        e.select(1);
        e.reset();
        e.prefill(prompt(1));
        rounds(e, wide_alone, kw);
        e.reset();
        for (uint32_t r = 0; r < 3; ++r) {
          e.select(r);
          e.prefill(prompt(r));
          rows3[r].ids.push_back(e.pending());
        }
        for (uint32_t i = 0; i < kRounds; ++i) rows_round(e, rows3, {3, kw, 3});
        for (uint32_t r = 0; r < 3; ++r) {
          e.select(r);
          e.reset();
        }
        e.select(0);
        bad += compare(&rows3[1], &wide_alone, 1, kw);
        for (uint32_t r : {0u, 2u}) bad += compare(&rows3[r], &alone_n[r], 1, 3);
      }
      // tp past 4 requests: a step over both row groups, the 32-row list (where built) with requests that do not
      // step (no rows in it, their state untouched) - requests 1, 3 and the last at K 3 each against itself alone,
      // then request 0, idle through those steps, alone against itself alone
      if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>) {
        if (rq::rows_group1(n) != 0) {
          const std::vector<uint32_t> who{1, 3, n - 1};
          std::vector<Run> rows_w(who.size()), alone_w;
          Run idle;
          for (uint32_t r : {0u, 1u, 3u, n - 1}) {
            e.select(r);
            e.prefill(prompt(r));
          }
          for (size_t i = 0; i < who.size(); ++i) {
            e.select(who[i]);
            rows_w[i].ids.push_back(e.pending());
            alone_w.push_back(alone_n[who[i]]);
          }
          for (uint32_t i = 0; i < kRounds; ++i) rows_round(e, rows_w.data(), {3, 3, 3}, who);
          e.select(0);
          rounds(e, idle, 3);
          for (uint32_t r : {0u, 1u, 3u, n - 1}) {
            e.select(r);
            e.reset();
          }
          e.select(0);
          bad += compare(rows_w.data(), alone_w.data(), uint32_t(who.size()), 3);
          bad += compare(&idle, &alone_n[0], 1, 3);
        }
      }
    }
  }
  std::printf("dflash seqs %s\n", bad ? "FAILED" : "OK");
  return bad;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s <checkpoint> <drafter> <prompt.ids> one|tp [weights-cache-dir] [seqs:N] [kv8] "
                 "[floor=PCT]\n",
                 argv[0]);
    return 2;
  }
  namespace cq = cli::qwen4exp;
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  const std::string mode = argv[4];
  CHECK(mode == "one" || mode == "tp");
  loader::DraftFormat f{};
  std::optional<loader::DFlashCheckpoint> ck;
  try {
    ck.emplace(loader::flash_next::open(argv[2], f));
  } catch (const std::exception& e) {
    std::printf("SKIP: the drafter: %s\n", e.what());
    return 77;
  }
  cq::DecodeArgs a;
  a.path = snap;
  a.pipe.mode = mode == "tp" ? cli::Parallel::Tp : cli::Parallel::One;
  a.lm_head = loader::LmHeadForm::Int8;
  a.prefill = true;
  a.seqs = 2;
  a.max_len = cli::MaxLenArg{false, 16384};
  a.host_experts = rq::CpuExperts::Mode::Off;
  double floor = 0;
  for (int i = 5; i < argc; ++i) {
    const std::string x = argv[i];
    if (x.rfind("seqs:", 0) == 0)
      a.seqs = uint32_t(std::atoi(x.c_str() + 5));
    else if (x.rfind("floor=", 0) == 0)
      floor = std::atof(x.c_str() + 6);
    else if (x == "kv8")
      a.kv8 = true;
    else
      a.weights_cache = x;
  }
  const model::Qwen4ExpDesc full = cq::checkpoint_desc(a.path, a.kv8, a.pf_int8());
  loader::flash_next::check(*ck, {full.name, full.layers, full.hidden, full.vocab});
  a.dflash = ck->desc();
  a.df_format = f;
  const Ids base = qwen4exp_rig::read_ids(argv[3], full.vocab);
  CHECK(base.size() >= std::max<size_t>(3000, a.seqs * 256 + 1500));
  const loader::Q4PleHost ple(loader::q4_ple_dir(snap));
  a.cards = mode == "one" ? 1 : cli::hardware_gate().cards;
  if (a.cards < 2 && mode != "one") {
    std::printf("SKIP: two cards\n");
    return 77;
  }
  auto c0 = std::make_unique<l0::Context>(0u);
  auto c1 = mode == "one" ? nullptr : std::make_unique<l0::Context>(*c0, 1u);
  std::vector<l0::Context*> ctx = {c0.get()};
  if (c1) ctx.push_back(c1.get());
  const std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), (c1 ? c1 : c0)->memory_bytes()};
  const cq::Settled s = cq::settle(full, a, dev, a.path, &ple);
  loader::Q4LoadedModel model = loader::load_qwen4exp(
      ctx, a.path, s.max_len, s.placement, a.lm_head, 0, false, s.tier ? &*s.tier : nullptr,
      s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(), a.weights_cache);
  model.desc.seqs = s.desc.seqs;
  CHECK(model.desc.seqs == a.seqs);
  const model::DFlashTargetShape shape{full.name, full.layers, full.hidden, full.vocab};
  cq::Q4Drafter drafter(ctx, model, a.pipe.tp(),
                        loader::load_drafter(cq::Q4Drafter::card(ctx, a.pipe.tp()), argv[2], shape,
                                             *model.parts[0].embed, f),
                        s.max_len, ck->desc().max_k());
  std::printf("dflash seqs: %s, max_len %u, the drafter %s\n", mode.c_str(), s.max_len,
              loader::draft_format_name(f));
  if (mode == "tp") {
    rq::Qwen4ExpTpEngine e(*c0, *c1, std::move(model), s.max_len, {}, a.host_experts, &drafter.d);
    drafter.attach(e, ctx, s.max_len);
    if (full.name == "qwen4-35b-a3b") {   // b70-serve's several requests on tp beside Qwen4-35B-A3B's drafter
      e.build_rows();
      CHECK(e.rows_built());
    }
    e.prepare_prefill();
    return run(e, drafter.d, ck->desc(), f, base, floor) ? 1 : 0;
  }
  runtime::PipelineOptions opt;
  rq::Qwen4ExpEngine e(*c0, std::move(model), s.max_len, false, opt, {}, a.host_experts, &drafter.d);
  drafter.attach(e, ctx, s.max_len);
  e.build_rows();   // b70-serve's several requests on one card
  CHECK(e.rows_built());
  e.prepare_prefill();
  return run(e, drafter.d, ck->desc(), f, base, floor) ? 1 : 0;
}
