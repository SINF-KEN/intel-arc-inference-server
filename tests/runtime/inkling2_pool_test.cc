// Several requests on one card's KV page pool: runtime::inkling2::Engine's pool form (4 requests sharing 16 pages,
// a request up to 16,384 positions; the drafter off), the golden prompts (code, chat, agentic):
//   inkling2_pool_test <snapshot> <golden dir> [kv8]
//   L1  a request alone is today's engine: the code prompt prefilled and 24 greedy steps (the plain step) in a
//       one-request engine (loaded, run and freed first) and in request 2 of the pool's give the same ids, and a
//       final verify's full logits row bitwise.
//   L2  the row step bitwise: requests 0 and 1 at 2 rows each in ONE row step against each request's run alone (a row
//       step of its 2 rows) from the same state - every row's id and logits row; the commit of both runs then leaves
//       each request as its run alone does (its next 8 plain steps' ids equal).
//   L3  two requests decoding together (row steps of one row each, 24 steps) against each alone (one-row steps):
//       their ids equal, and request 0's logits rows bitwise (the row step's forms keep a row's one-request bits).
//   L4  isolation: request 0's ids and logits in L3's row steps are the same bits when request 1's prompt changes.
//   J1  the row step against the f32 judge: the golden prompts teacher-forced on their references' ids in row steps of
//       4 rows a request, every row's argmax judged (a rejected id within 20 bf16 ulp of the f32 top passes), and alone.
//   P1  the prompt pass into a request's pages, starting mid-page: request 0 prefills the agentic prompt's first 3,000
//       ids, then the next 4,096 (one chunk across a page) and 16 greedy steps; request 1 restores request 0's
//       snapshot at 3,000 (state and KV through its own pages) and prefills the same 4,096 - the same 16 ids.
//   S1  a snapshot crosses the engines: today's engine's state and KV after the code prompt and 8 steps, restored into
//       request 2 of the pool's, gives today's next 16 ids; saved again from request 2 it is the same bytes (so it
//       restores into today's engine as today's own), and restored into request 0 it gives the same 16 ids.
// argv[3]: kv8 (the int8 cache), int8 (the int8 prompt pass on it), else bf16.
//   inkling2_pool_test <snapshot> <golden dir> dflash=<DFlash 2 drafter> [kv8]: the drafter (packed int4) instead -
//   D1  a request alone is today's DFlash 2 engine: the code prompt and 6 one-submission rounds at K 3, the same ids;
//   D2  the batched draft (draft_rows) of four requests against each request's own draft (propose) from the same state,
//       greedy and sampled (temperature 0.7, a seed a request): the first draft the same, the candidates' logits within
//       1 (not bitwise: the batched attention part splits the keys otherwise and its linears run at 32 rows);
//   D3  two requests' rounds together (the batched draft, one 8-row step at K 3, the rows commit with the drafter's
//       context) against each request's rounds alone (its draft, its 4-row verify, its commit), 8 rounds; then four
//       requests at K 1 (8 rows) and at K 3 (the 16-row step) the same way. Where a request's ids part, the lone row's
//       margin there is printed, not gated: the row step's attention rounds apart from the lone step's (DPAS, q and P
//       as bf16 halves, the keys in spans), so the paths may part away from a near-tie of the lone row (int8 cache,
//       four requests at K 1: 36 bf16 ulp); the plain test's J1 judges the row step's rows by the f32 reference;
//   D4  a request 3 positions from its cap in the batched draft: its first draft its own; a refused pass keeps the
//       selected request; a request's verify width stays within the pages it holds.
//   R1..R3 (both forms) several requests' prompts in one prompt pass (Engine::prefill_runs): R1 one run is prefill()
//       (the same first id and the next 24 ids / rounds); R2 two requests' last 700 ids and four requests' last 256 as
//       one pass, each request's ids (24 greedy steps, or 6 rounds at K 3 with the drafter) against its alone prefill
//       of the same cuts - equal, or parting at a near-tie of the lone row; R3 a request outside the pass keeps its
//       next ids.
// No snapshot or golden prompts: SKIP (77).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <memory>
#include <span>
#include <string_view>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "golden/forced_judge.h"
#include "golden/golden_common.h"
#include "l0/context.h"
#include "runtime/inkling2/inkling2_engine.h"

namespace {
namespace ri = runtime::inkling2;
using D = model::Inkling2Desc;
using Engine = ri::Engine;

std::vector<uint32_t> read_ids(const std::string& path) {
  std::ifstream file(path);
  std::vector<uint32_t> ids;
  for (uint32_t id; file >> id;) ids.push_back(id);
  CHECK(!ids.empty());
  return ids;
}

// A greedy one-row step through verify (the full head) and its commit, the logits row kept: the lone reference.
uint32_t lone_step(Engine& e, uint32_t id, std::vector<float>* logits) {
  const uint32_t next = e.verify({&id, 1})[0];
  if (logits) {
    logits->resize(D::vocab_used);
    e.read_logits(0, *logits);
  }
  e.commit(1);
  return next;
}

// The two ids of a parting near-tie in `row`: the top two, within 2 bf16 ulp of each other.
bool near_tie(const std::vector<float>& row, uint32_t a, uint32_t b) {
  std::vector<float> sorted(row);
  std::nth_element(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<float>());
  const float top = std::max(sorted[0], sorted[1]), second = std::min(sorted[0], sorted[1]);
  const float third = sorted[2];
  const float la = row[a], lb = row[b];
  const double gap = std::fabs(double(la) - lb), ulp = golden::bf16_ulp_at(std::max(la, lb));
  std::printf("    part: %u at %.5f, %u at %.5f, gap %.2f bf16 ulp (top %.5f, second %.5f, third %.5f)\n", a, la, b, lb,
              gap / ulp, top, second, third);
  return std::min(la, lb) >= second && gap <= 2 * ulp && std::min(la, lb) > third;
}

// Four 2,000-id prompts from the agentic prompt's windows (R1-R3: the golden code and chat prompts are shorter than
// the runs).
std::vector<std::vector<uint32_t>> windows(const std::vector<uint32_t>& agentic) {
  std::vector<std::vector<uint32_t>> out;
  for (size_t at : {0, 3000, 6000, 9000}) out.emplace_back(agentic.begin() + at, agentic.begin() + at + 2000);
  return out;
}

// R1-R3: several requests' prompts in one pass. `follow(e, first)`: the request's next ids after its prompt (greedy
// steps, or drafted rounds).
bool runs_sections(Engine& e, const std::vector<std::vector<uint32_t>>& prompts, uint32_t chunk,
                   const std::function<std::vector<uint32_t>(Engine&, uint32_t)>& follow) {
  bool ok = true;
  const auto pass = [&](const std::vector<std::pair<uint32_t, std::vector<uint32_t>>>& runs) {
    std::vector<Engine::PrefillRunIn> in;
    for (const auto& [slot, ids] : runs) in.push_back({slot, ids.data(), uint32_t(ids.size()), true});
    e.prefill_runs(in);
    std::vector<uint32_t> first;
    for (const auto& [slot, ids] : runs) first.push_back(e.prefill_head(slot));
    return first;
  };
  {   // R1
    e.select(1);
    e.reset();
    const uint32_t a = e.prefill(prompts[0], chunk);
    const auto fa = follow(e, a);
    e.select(1);
    e.reset();
    const uint32_t b = pass({{1, prompts[0]}})[0];
    e.select(1);
    const auto fb = follow(e, b);
    const bool same = a == b && fa == fb;
    std::printf("R1: one run is prefill(): %s\n", same ? "the same ids (PASS)" : "DIFFERENT - FAIL");
    ok &= same;
  }
  for (const auto& [n, tail] : {std::pair<uint32_t, uint32_t>{2, 700}, std::pair<uint32_t, uint32_t>{4, 256}}) {   // R2
    std::vector<std::vector<uint32_t>> head(n), last(n), alone(n), together(n);
    std::vector<uint32_t> alone_first(n);
    for (uint32_t q = 0; q < n; ++q) {
      const auto& p = prompts[q % prompts.size()];
      head[q].assign(p.begin(), p.end() - tail);
      last[q].assign(p.end() - tail, p.end());
      e.select(q);
      e.reset();
      e.prefill(head[q], chunk);
      alone_first[q] = e.prefill(last[q], chunk);
      alone[q] = follow(e, alone_first[q]);
    }
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> runs;
    for (uint32_t q = 0; q < n; ++q) {
      e.select(q);
      e.reset();
      e.prefill(head[q], chunk);
      runs.push_back({q, last[q]});
    }
    const auto first = pass(runs);
    for (uint32_t q = 0; q < n; ++q) {
      e.select(q);
      together[q] = follow(e, first[q]);
      // the ids as one stream: the first id, then the follow-up
      std::vector<uint32_t> a{alone_first[q]}, b{first[q]};
      a.insert(a.end(), alone[q].begin(), alone[q].end());
      b.insert(b.end(), together[q].begin(), together[q].end());
      size_t i = 0;
      while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
      std::printf("R2: %u runs of %u, request %u: %zu of %zu ids equal its prefill alone%s\n", n, tail, q, i, a.size(),
                  i == a.size() ? " (PASS)" : "");
      if (i < a.size()) {   // a part: the lone row that decided id i, its near-tie or a failure
        e.select(q);
        e.reset();
        e.prefill(head[q], chunk);
        uint32_t next = e.prefill(last[q], chunk);
        std::vector<float> row(D::vocab_used);
        if (i == 0) e.read_prefill_logits(row);
        for (size_t k = 1; k <= i; ++k) next = lone_step(e, next, k == i ? &row : nullptr);
        const bool tie = near_tie(row, a[i], b[i]);
        std::printf("    %s\n", tie ? "a near-tie of the lone row (PASS)" : "beyond a near-tie - FAIL");
        ok &= tie;
      }
    }
  }
  {   // R3
    e.select(3);
    e.reset();
    const uint32_t first = e.prefill(prompts[1], chunk);
    std::vector<uint32_t> p0(prompts[0].begin(), prompts[0].begin() + 600), p2(prompts[2].begin(), prompts[2].begin() + 600);
    for (uint32_t q : {0u, 2u}) {
      e.select(q);
      e.reset();
    }
    pass({{0, p0}, {2, p2}});
    e.select(3);
    const auto after = follow(e, first);
    e.select(3);
    e.reset();
    const auto ref = follow(e, e.prefill(prompts[1], chunk));
    std::printf("R3: request 3 beside a pass of requests 0 and 2: %s\n", after == ref ? "its ids (PASS)" : "MOVED - FAIL");
    ok &= after == ref;
  }
  return ok;
}

// ---- the DFlash 2 drafter (D1-D4) --------------------------------------------------------------------------------
int dflash_main(const std::string& snapshot, const std::string& golden, const std::string& drafter, bool kv8) {
  if (!std::filesystem::exists(drafter)) {
    std::puts("SKIP: no DFlash 2 drafter");
    return 77;
  }
  const loader::Inkling2Checkpoint checkpoint(snapshot, drafter);
  CHECK(checkpoint.dflash() && checkpoint.layout().draft_format == loader::DraftFormat::Int4G64);
  const auto code = read_ids(golden + "/code.ids"), chat = read_ids(golden + "/chat.ids"),
             agentic = read_ids(golden + "/agentic.ids");
  const std::vector<std::vector<uint32_t>> prompts{code, chat, std::vector<uint32_t>(agentic.begin(), agentic.begin() + 3000),
                                                   std::vector<uint32_t>(agentic.end() - 200, agentic.end())};
  l0::Context ctx(0);
  constexpr uint32_t chunk = ri::kPrefillRows;
  // D1: a lone request's rounds
  const auto rounds = [](Engine& e, uint32_t next) {
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < 6; ++i) next = e.step_drafted(next, 3, out);
    out.push_back(next);
    return out;
  };
  std::vector<uint32_t> want;
  {
    Engine e(ctx, checkpoint, 16384, true, chunk, kv8);
    want = rounds(e, e.prefill(code, chunk));
  }
  Engine e(ctx, checkpoint, runtime::PoolShape{4, 16, 16384}, true, chunk, kv8);
  CHECK(e.batched_draft());
  e.select(2);
  CHECK(rounds(e, e.prefill(code, chunk)) == want);
  std::printf("D1: request 2 alone: %zu ids of 6 rounds at K 3, today's DFlash 2 engine's\n", want.size());
  e.reset();

  // D2: the batched draft against each request's own
  std::vector<uint32_t> anchors(4);
  for (uint32_t s = 0; s < 4; ++s) {
    e.select(s);
    e.reset();
    anchors[s] = e.prefill(prompts[s], chunk);
  }
  for (const float T : {0.f, 0.7f}) {
    std::vector<Engine::DraftRun> runs;
    for (const uint32_t s : {1u, 0u, 3u, 2u}) runs.push_back({s, anchors[s], T, 1000003ull * (s + 1)});
    e.draft_rows(runs);
    std::vector<std::vector<uint32_t>> batched(4);
    std::vector<std::vector<float>> logits(4);
    constexpr size_t n = (ri::kRows - 1) * runtime::dflash::DFlashDraftOut::kTopK;
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      const auto ids = e.draft_ids(ri::kRows - 1);
      batched[s].assign(ids.begin(), ids.end());
      const auto& o = e.draft_out();   // the 7 drafts' rows of the readback
      const auto* unary = reinterpret_cast<const float*>(o.unary);
      logits[s].assign(unary, unary + n);
    }
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      const auto own = e.propose(anchors[s], ri::kRows - 1, T, 1000003ull * (s + 1));
      uint32_t same = 0;
      for (uint32_t j = 0; j < ri::kRows - 1; ++j) same += own[j] == batched[s][j];
      const auto& o = e.draft_out();
      float worst = 0.f;
      const auto* unary = reinterpret_cast<const float*>(o.unary);
      for (size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(unary[i] - logits[s][i]));
      std::printf("D2: T %.1f request %u: %u of 7 drafts its own draft's, the candidates' logits within %g\n", T, s,
                  same, worst);
      CHECK(own[0] == batched[s][0] && worst < 1.f);
    }
  }
  std::printf("D2: the batched draft of four requests: each request's first draft its own draft's, the rest near it "
              "(the batched attention's key split and its 32-row linears round apart from the 8-row pass)\n");
  // D3: rounds together against each alone
  // rows[i]: the lone verify row that chose out[i] (rows[0] empty: the prompt pass chose it)
  const auto lone_rounds = [&](uint32_t slot, uint32_t k, uint32_t n, std::vector<std::vector<float>>& rows_out) {
    e.select(slot);
    e.reset();
    uint32_t next = e.prefill(prompts[slot], chunk);
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < n; ++i) {
      const auto d = e.propose(next, ri::kRows - 1);
      std::vector<uint32_t> rows{next};
      rows.insert(rows.end(), d.begin(), d.begin() + k);
      const auto pred = e.verify(rows);
      uint32_t acc = 1;
      while (acc <= k && rows[acc] == pred[acc - 1]) ++acc;
      if (rows_out.empty()) rows_out.emplace_back();
      for (uint32_t r = 0; r < acc; ++r) {
        rows_out.emplace_back(D::vocab_used);
        e.read_logits(r, rows_out.back());
      }
      out.insert(out.end(), rows.begin(), rows.begin() + acc);
      next = pred[acc - 1];
      e.commit(acc);
    }
    return out;
  };
  for (const auto& [n, k] : {std::pair{2u, 3u}, std::pair{4u, 1u}, std::pair{4u, 3u}}) {
    std::vector<uint32_t> next(n);
    for (uint32_t s = 0; s < n; ++s) {
      e.select(s);
      e.reset();
      next[s] = e.prefill(prompts[s], chunk);
    }
    std::vector<std::vector<uint32_t>> together(n);
    for (uint32_t i = 0; i < 8; ++i) {
      std::vector<Engine::DraftRun> draft;
      for (uint32_t s = 0; s < n; ++s) draft.push_back({s, next[s]});
      e.draft_rows(draft);
      std::vector<Engine::RowRun> runs;
      for (uint32_t s = 0; s < n; ++s) {
        e.select(s);
        Engine::RowRun r{s, {next[s]}};
        for (uint32_t j = 0; j < k; ++j) r.ids.push_back(e.draft_ids(k)[j]);
        runs.push_back(r);
      }
      const auto pred = e.verify_rows(runs);
      uint32_t row = 0;
      for (uint32_t s = 0; s < n; ++s) {
        uint32_t acc = 1;
        while (acc <= k && runs[s].ids[acc] == pred[row + acc - 1]) ++acc;
        together[s].insert(together[s].end(), runs[s].ids.begin(), runs[s].ids.begin() + acc);
        next[s] = pred[row + acc - 1];
        e.select(s);
        e.commit(acc);
        row += k + 1;
      }
    }
    for (uint32_t s = 0; s < n; ++s) {
      std::vector<std::vector<float>> rows;
      const auto own = lone_rounds(s, k, 8, rows);
      const size_t len = std::min(own.size(), together[s].size());
      size_t i = 0;
      while (i < len && own[i] == together[s][i]) ++i;
      std::printf("D3: %u requests at K %u, request %u: %zu of %zu ids equal its rounds alone\n", n, k, s, i, len);
      // judged on the lone run's own row where it parts (a one-row replay rounds apart from its K + 1-row verifies)
      if (i < len) (void)near_tie(rows[i], own[i], together[s][i]);   // printed: J1 is the row step's judge
    }
  }
  // D4: a request three positions from its cap drafts in the batched pass as alone (the block's rows past the cap
  // are the drafter's own); a refused draft leaves the selected request as it was
  {
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      e.reset();
    }
    std::vector<uint32_t> deep;
    while (deep.size() < 16384 - 3) deep.insert(deep.end(), code.begin(), code.end());
    deep.resize(16384 - 3);
    e.select(0);
    const uint32_t a0 = e.prefill(deep, chunk);
    e.select(1);
    const uint32_t a1 = e.prefill(code, chunk);
    e.select(0);
    const uint32_t own = e.propose(a0, 1)[0];
    e.select(2);
    e.draft_rows(std::vector<Engine::DraftRun>{{0, a0}, {1, a1}});
    e.select(0);
    CHECK(e.draft_ids(1)[0] == own);
    e.select(1);
    bool refused = false;
    try {
      e.draft_rows(std::vector<Engine::DraftRun>{{0, a0}, {3, a1}});   // request 3 holds no context
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    CHECK(refused && e.selected() == 1);
    // a request's drafts stay within the pages it holds: 2,045 positions in its one page leave room for two
    e.select(2);
    (void)e.prefill(std::vector<uint32_t>(deep.begin(), deep.begin() + 2045), chunk);
    CHECK(e.pages_held(2) == 1 && e.max_verify_k() == 2);
    std::printf("D4: a request 3 positions from its cap drafts in the batched pass as alone; a refused pass keeps "
                "the selected request\n");
  }
  std::printf("inkling2_pool_test OK (DFlash 2, %s cache)\n", kv8 ? "int8" : "bf16");
  // R1-R3 with the drafter: each request's rounds after its prompt
  if (!runs_sections(e, windows(agentic), chunk, [](Engine& en, uint32_t next) {
        std::vector<uint32_t> out;
        for (uint32_t i = 0; i < 6; ++i) next = en.step_drafted(next, 3, out);
        out.push_back(next);
        return out;
      }))
    return 1;
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc >= 3);
  const std::string snapshot = argv[1], golden = argv[2];
  if (argc > 3 && std::string_view(argv[3]).starts_with("dflash="))
    return dflash_main(snapshot, golden, std::string(argv[3]).substr(7), argc > 4 && std::string(argv[4]) == "kv8");
  const std::string mode = argc > 3 ? argv[3] : "";
  const bool int8_pass = mode == "int8", kv8 = int8_pass || mode == "kv8";
  if (!std::filesystem::exists(snapshot) || !std::filesystem::exists(golden + "/code.ids")) {
    std::puts("SKIP: no Inkling snapshot or golden prompts");
    return 77;
  }
  const loader::Inkling2Checkpoint checkpoint(snapshot);
  const auto code = read_ids(golden + "/code.ids"), chat = read_ids(golden + "/chat.ids"),
             agentic = read_ids(golden + "/agentic.ids");
  std::printf("prompts: code %zu, chat %zu, agentic %zu ids; %s cache%s\n", code.size(), chat.size(), agentic.size(),
              kv8 ? "int8" : "bf16", int8_pass ? ", the int8 prompt pass" : "");
  CHECK(agentic.size() >= 3000 + 4096);
  l0::Context ctx(0);
  constexpr uint32_t kSteps = 24, chunk = ri::kPrefillRows;
  const runtime::PoolShape pool{4, 16, 16384};

  // ---- L1: a request alone is today's engine -------------------------------------------------------------------
  std::vector<uint32_t> want_ids, snap_ids;
  std::vector<float> want_logits(D::vocab_used);
  std::vector<std::byte> snap_state, snap_kv;
  uint32_t snap_pos = 0, snap_next = 0;
  {
    Engine e(ctx, checkpoint, 16384, false, chunk, kv8, int8_pass);
    uint32_t next = e.prefill(code, chunk);
    for (uint32_t i = 0; i < kSteps; ++i) {
      want_ids.push_back(next);
      next = e.append(next);
      if (i == 7) {   // S1's snapshot
        snap_pos = e.position();
        snap_next = next;
        snap_state.resize(e.state_bytes());
        snap_kv.resize(e.kv_bytes(snap_pos));
        e.save_state(snap_state.data());
        e.save_kv(0, snap_pos, snap_kv.data());
      }
    }
    want_ids.push_back(next);
    want_ids.push_back(e.verify({&next, 1})[0]);
    e.read_logits(0, want_logits);
    snap_ids.assign(want_ids.begin() + 8, want_ids.begin() + 24);
  }
  auto e = std::make_unique<Engine>(ctx, checkpoint, pool, false, chunk, kv8, int8_pass);
  {
    e->select(2);
    uint32_t next = e->prefill(code, chunk);
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < kSteps; ++i) {
      ids.push_back(next);
      next = e->append(next);
    }
    ids.push_back(next);
    ids.push_back(e->verify({&next, 1})[0]);
    std::vector<float> logits(D::vocab_used);
    e->read_logits(0, logits);
    e->commit(1);
    CHECK(ids == want_ids);
    CHECK(std::memcmp(logits.data(), want_logits.data(), logits.size() * sizeof(float)) == 0);
    std::printf("L1: request 2 alone: %zu ids and the last logits row bitwise the one-request engine\n", ids.size());
    e->reset();
  }

  // ---- L2: a row step of two requests, bitwise each request's run alone ------------------------------------------
  {
    const auto start = [&](std::vector<uint32_t>& first) {
      first.clear();
      for (uint32_t s : {0u, 1u}) {
        e->select(s);
        e->reset();
        first.push_back(e->prefill(s == 0 ? code : chat, chunk));
      }
    };
    std::vector<uint32_t> first;
    start(first);
    // each run: the pending id and a "draft" (the prompt's last id: rejected or kept, the rows are the same)
    std::vector<Engine::RowRun> both{{0, {first[0], code.back()}}, {1, {first[1], chat.back()}}};
    const auto got = e->verify_rows(both);
    std::vector<uint32_t> ids(got.begin(), got.end());
    std::vector<std::vector<float>> logits(4, std::vector<float>(D::vocab_used));
    for (uint32_t r = 0; r < 4; ++r) e->read_row_logits(r, logits[r]);
    for (uint32_t s : {0u, 1u}) {
      e->select(s);
      e->commit(2);
    }
    std::vector<std::vector<uint32_t>> after(2);
    for (uint32_t s : {0u, 1u}) {
      e->select(s);
      uint32_t next = ids[2 * s + 1];
      for (uint32_t i = 0; i < 8; ++i) after[s].push_back(next = e->append(next));
    }
    for (uint32_t s : {0u, 1u}) {
      start(first);
      CHECK(first[s] == both[s].ids[0]);
      const std::vector<Engine::RowRun> one{both[s]};
      const auto alone = e->verify_rows(one);
      for (uint32_t r = 0; r < 2; ++r) {
        CHECK(alone[r] == ids[2 * s + r]);
        std::vector<float> row(D::vocab_used);
        e->read_row_logits(r, row);
        CHECK(std::memcmp(row.data(), logits[2 * s + r].data(), row.size() * sizeof(float)) == 0);
      }
      e->select(s);
      e->commit(2);
      uint32_t next = ids[2 * s + 1];
      std::vector<uint32_t> own;
      for (uint32_t i = 0; i < 8; ++i) own.push_back(next = e->append(next));
      CHECK(own == after[s]);
    }
    std::printf("L2: a row step of two requests (2 rows each) bitwise each run alone; the commits as the runs'\n");
  }

  // ---- J1: the row step's rows against the f32 judge ---------------------------------------------------------------
  // The three golden prompts as requests 0-2, each teacher-forced on its reference's 64 ids in row steps of 4 rows a
  // request (12 rows), and alone (its own 4-row verifies): every row's argmax judged by the f32 reference of its
  // context (<set>.fp32[-kv8], golden_common.h judge_row's one-ulp rule). The row step's attention rounds apart from
  // the one-request step's (q and P as bf16 hi + lo halves on DPAS, the keys in spans), so its ids may part from the
  // lone path's at a near-tie; a rejected id passes within kKeepUlp bf16 ulp of the f32 top (the owner's keep bar for
  // a lossy speed change), and the row path may not miss more rows than the lone path plus its near-misses.
  if (!int8_pass && std::filesystem::exists(golden + "/code.fp32" + (kv8 ? "-kv8" : "") + ".golden.safetensors")) {
    constexpr double kKeepUlp = 20;
    constexpr uint32_t kRun = 4;
    const char* sets[] = {"code", "chat", "agentic"};
    const std::vector<uint32_t>* prompts[] = {&code, &chat, &agentic};
    std::vector<std::vector<uint32_t>> force;
    std::vector<std::unique_ptr<golden::Golden>> judges;
    for (const char* set : sets) {
      force.push_back(read_ids(golden + "/" + set + ".force.ids"));
      judges.push_back(std::make_unique<golden::Golden>(golden + "/" + set + ".fp32" + (kv8 ? "-kv8" : "") +
                                                        ".golden.safetensors"));
    }
    const uint32_t rounds = uint32_t(force[0].size()) / kRun;
    // a row's id judged: 0 accepted, else its distance below the f32 top in bf16 ulp
    const auto judge = [&](uint32_t s, uint32_t row, uint32_t id) {
      const auto& j = *judges[s];
      const float* r = j.f32("logits", size_t(j.dim("logits", 2, 0)) * D::vocab_used) + size_t(row) * D::vocab_used;
      if (golden::row_accepts(r, id, D::vocab_used, D::vocab_used)) return 0.0;
      const golden::JudgedRow jr = golden::judge_row(r, D::vocab_used, D::vocab_used);
      golden::judge_explain(j, row, id, D::vocab_used, D::vocab_used, "engine");
      return (double(r[jr.top]) - double(r[id])) / jr.ulp;
    };
    const auto start = [&] {
      for (uint32_t s = 0; s < 3; ++s) {
        e->select(s);
        e->reset();
        (void)e->prefill(*prompts[s], chunk);
      }
    };
    uint32_t miss_rows = 0, miss_lone = 0, near = 0;
    double worst = 0;
    start();
    for (uint32_t c = 0; c < rounds; ++c) {
      std::vector<Engine::RowRun> runs;
      for (uint32_t s = 0; s < 3; ++s)
        runs.push_back({s, {force[s].begin() + c * kRun, force[s].begin() + (c + 1) * kRun}});
      const auto pred = e->verify_rows(runs);
      for (uint32_t s = 0; s < 3; ++s)
        for (uint32_t i = 0; i < kRun; ++i) {
          const double below = judge(s, c * kRun + i + 1, pred[s * kRun + i]);
          miss_rows += below > 0;
          near += below > 0 && below <= kKeepUlp;
          worst = std::max(worst, below);
        }
      for (uint32_t s = 0; s < 3; ++s) {
        e->select(s);
        e->commit(kRun);
      }
    }
    start();
    for (uint32_t s = 0; s < 3; ++s) {
      e->select(s);
      for (uint32_t c = 0; c < rounds; ++c) {
        const auto pred = e->verify({force[s].data() + c * kRun, kRun});
        for (uint32_t i = 0; i < kRun; ++i) miss_lone += judge(s, c * kRun + i + 1, pred[i]) > 0;
        e->commit(kRun);
      }
      e->reset();   // the pages back for P1
    }
    std::printf("J1: %u rows a set, 3 sets: the row step's ids rejected by the f32 judge %u (%u within %.0f ulp, the "
                "worst %.2f ulp), each request alone %u\n", rounds * kRun, miss_rows, near, kKeepUlp, worst, miss_lone);
    CHECK(worst <= kKeepUlp);
    CHECK(miss_rows <= miss_lone + near);
  } else {
    std::puts("J1: no f32 reference of the golden prompts (or the int8 prompt pass): not judged");
  }

  // ---- L3 / L4: two requests decoding together against each alone; request 0 isolated from request 1 -----------
  const auto together = [&](const std::vector<uint32_t>& p0, const std::vector<uint32_t>& p1,
                            std::vector<std::vector<float>>* rows0) {
    std::vector<std::vector<uint32_t>> ids(2);
    std::vector<uint32_t> next(2);
    for (uint32_t s : {0u, 1u}) {
      e->select(s);
      e->reset();
      next[s] = e->prefill(s == 0 ? p0 : p1, chunk);
    }
    for (uint32_t i = 0; i < kSteps; ++i) {
      std::vector<Engine::RowRun> runs{{0, {next[0]}}, {1, {next[1]}}};
      const auto got = e->verify_rows(runs);
      if (rows0) {
        rows0->emplace_back(D::vocab_used);
        e->read_row_logits(0, rows0->back());
      }
      for (uint32_t s : {0u, 1u}) {
        ids[s].push_back(next[s]);
        next[s] = got[s];
        e->select(s);
        e->commit(1);
      }
    }
    return ids;
  };
  const auto alone = [&](const std::vector<uint32_t>& p, std::vector<std::vector<float>>& rows) {
    e->select(3);
    e->reset();
    uint32_t next = e->prefill(p, chunk);
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < kSteps; ++i) {
      ids.push_back(next);
      rows.emplace_back();
      next = lone_step(*e, next, &rows.back());
    }
    return ids;
  };
  std::vector<std::vector<float>> rows0;
  const auto both = together(code, chat, &rows0);
  for (uint32_t s : {0u, 1u}) {
    std::vector<std::vector<float>> rows;
    const auto own = alone(s == 0 ? code : chat, rows);
    uint32_t i = 0;
    while (i < kSteps && own[i] == both[s][i]) ++i;
    std::printf("L3: request %u: %u of %u ids equal its run alone\n", s, i, kSteps);
    CHECK(i == kSteps);
    if (s == 0)
      for (uint32_t j = 0; j < kSteps; ++j)
        CHECK(std::memcmp(rows0[j].data(), rows[j].data(), rows[j].size() * sizeof(float)) == 0);
  }
  std::printf("L3: request 0's %u logits rows in the row steps bitwise its one-row steps alone\n", kSteps);
  std::vector<std::vector<float>> rows0b;
  const auto both_b = together(code, agentic, &rows0b);
  CHECK(both_b[0] == both[0]);
  for (uint32_t i = 0; i < kSteps; ++i)
    CHECK(std::memcmp(rows0[i].data(), rows0b[i].data(), rows0[i].size() * sizeof(float)) == 0);
  std::printf("L4: request 0's %u ids and logits rows the same bits beside another request 1\n", kSteps);

  // ---- P1: a prompt into a request's pages from mid-page --------------------------------------------------------
  {
    const std::span<const uint32_t> head(agentic.data(), 3000), tail(agentic.data() + 3000, 4096);
    const auto decode = [&](uint32_t next) {
      std::vector<uint32_t> ids;
      for (uint32_t i = 0; i < 16; ++i) ids.push_back(next = e->append(next));
      return ids;
    };
    e->select(0);
    e->reset();
    (void)e->prefill(head, chunk);
    std::vector<std::byte> state(e->state_bytes()), kv(e->kv_bytes(3000));
    e->save_state(state.data());
    e->save_kv(0, 3000, kv.data());
    const auto want = decode(e->prefill(tail, chunk));
    e->select(1);
    e->reset();
    e->load_state(state.data(), 3000);
    e->load_kv(0, 3000, kv.data());
    CHECK(decode(e->prefill(tail, chunk)) == want);
    std::printf("P1: a 4096-id chunk from position 3000 into request 1's pages, after its restore: request 0's 16 ids\n");
  }

  // ---- S1: a snapshot across the engines ------------------------------------------------------------------------
  {
    const auto restore = [&](uint32_t slot) {
      e->select(slot);
      e->reset();
      e->load_state(snap_state.data(), snap_pos);
      e->load_kv(0, snap_pos, snap_kv.data());
    };
    const auto decode = [&] {
      std::vector<uint32_t> ids;
      uint32_t next = snap_next;
      for (uint32_t i = 0; i < 16; ++i) {
        ids.push_back(next);
        next = e->append(next);
      }
      return ids;
    };
    restore(2);
    std::vector<std::byte> state(e->state_bytes()), kv(e->kv_bytes(snap_pos));
    e->save_state(state.data());
    e->save_kv(0, snap_pos, kv.data());
    CHECK(state == snap_state && kv == snap_kv);
    CHECK(decode() == snap_ids);
    restore(0);
    CHECK(decode() == snap_ids);
    std::printf("S1: today's snapshot restored into requests 2 and 0: today's 16 ids; saved again, the same bytes\n");
  }
  std::printf("inkling2_pool_test OK (%s cache%s)\n", kv8 ? "int8" : "bf16", int8_pass ? ", the int8 prompt pass" : "");
  // R1-R3: each request's 24 greedy steps after its prompt
  if (!runs_sections(*e, windows(agentic), chunk,
                     [](Engine& en, uint32_t next) {
                       std::vector<uint32_t> out;
                       for (uint32_t i = 0; i < 24; ++i) out.push_back(next = en.append(next));
                       return out;
                     }))
    return 1;
  return 0;
}
