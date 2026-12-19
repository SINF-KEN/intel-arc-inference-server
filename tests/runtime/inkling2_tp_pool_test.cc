// Several requests on the two tp cards' KV page pools: runtime::inkling2::TpEngine's pool form (4 requests sharing 16
// pages a card, a request up to 16,384 positions), the golden prompts (code, chat, agentic):
//   inkling2_tp_pool_test <snapshot> <golden dir> [kv8] [dflash=<DFlash 2 drafter>]
//   T1  a request alone is today's tp engine: the code prompt and 24 plain steps in a one-request tp engine (loaded,
//       run and freed first) and in request 2 of the pool's give the same ids; with the drafter, 6 one-submission
//       rounds at K 3 the same.
//   T2  the cards' page tables stay equal: after a prompt (pages taken), a shared page (share_page), a write into the
//       shared page (made private: a fresh page in its place) and a reset (pages given back), each card's device
//       table is the other's.
//   T3  four requests at once: their prompts, then 16 row steps of every request's one row (with the drafter: each
//       request's own draft, then the row step of its anchor and one draft) - both cards' ids equal every step (the
//       engine holds them; a request's pages taken between a row step and its commits, as the scheduler takes them),
//       and each request's ids against its own one-row steps alone, reported where they part.
//   T6  the 16-row step: the four requests again from their prompts, row steps of 4 rows each (the anchor and 3
//       drafts: its own draft pass, or without the drafter its anchor repeated), the accepted prefix kept - both cards'
//       ids equal every step, each request's ids against its one-row steps alone as in T3.
//   T7  (with the drafter) the batched draft (draft_rows: every request's block in one draft list a card, the head's
//       halves merged through one all-reduce row) of four requests against each request's own draft (propose) from
//       the same state, greedy and sampled (temperature 0.7, a seed a request): both cards' drafts equal (the engine
//       holds them), the first draft each request's own, the 7 drafts and the candidates' logits printed (inkling2_pool
//       _test's D2 bar: the batched attention's key split and its 32-row linears round apart from the 8-row pass).
//   T8  (with the drafter) the server's flow (cli::SlotsEngineT): request 0's prompt and one lone round, request 1's
//       prompt ending through the split-last replay (a one-row verify) while request 0's commit is deferred, request
//       0's next lone rounds its ids alone, then both in row steps with the batched draft (both cards' drafts equal).
//   T5  a row step the pool cannot cover (one request's run takes the last free page, the next run needs one more):
//       refused, both cards' pools and tables alike and every card on the request selected before.
//   T4  a crossing that fails (one card's list left out) with several requests: every step fails until every
//       request is reset, then a request runs the same ids as before.
// T2 also restores a snapshot into a shared page from below the restored position: the page becomes the request's own.
// Two cards; no snapshot or golden prompts: SKIP (77).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "cli/slots_engine.h"
#include "l0/context.h"
#include "runtime/inkling2/inkling2_tp_engine.h"

namespace {
namespace ri = runtime::inkling2;
using D = model::Inkling2Desc;
using Tp = ri::TpEngine;
constexpr uint32_t kCap = 16384;

std::vector<uint32_t> read_ids(const std::string& path) {
  std::ifstream file(path);
  std::vector<uint32_t> ids;
  for (uint32_t id; file >> id;) ids.push_back(id);
  CHECK(!ids.empty());
  return ids;
}

// A greedy one-row step through verify and its commit.
uint32_t lone_step(Tp& e, uint32_t id) {
  const uint32_t next = e.verify({&id, 1})[0];
  e.commit(1);
  return next;
}

void same_tables(Tp& e, const char* after) {
  if (e.page_table(0) != e.page_table(1)) {
    std::fprintf(stderr, "the cards' page tables differ after %s\n", after);
    CHECK(false);
  }
}
}  // namespace

int main(int argc, char** argv) {
  std::string drafter;
  if (argc >= 4 && std::string_view(argv[argc - 1]).starts_with("dflash=")) drafter = argv[--argc] + 7;
  CHECK(argc == 3 || (argc == 4 && std::string_view(argv[3]) == "kv8"));
  const bool kv8 = argc == 4;
  if (!std::filesystem::exists(argv[1]) || !std::filesystem::exists(std::string(argv[2]) + "/code.ids") ||
      (!drafter.empty() && !std::filesystem::exists(drafter))) {
    std::puts("SKIP: no Inkling snapshot, golden prompts or drafter");
    return 77;
  }
  if (l0::Context::gpu_count() < 2) {
    std::puts("SKIP: one card");
    return 77;
  }
  const bool draft = !drafter.empty();
  const loader::Inkling2Checkpoint checkpoint = draft ? loader::Inkling2Checkpoint(argv[1], drafter)
                                                      : loader::Inkling2Checkpoint(argv[1]);
  const std::string golden = argv[2];
  const auto code = read_ids(golden + "/code.ids"), chat = read_ids(golden + "/chat.ids"),
             agentic = read_ids(golden + "/agentic.ids");
  const std::vector<std::vector<uint32_t>> prompts{code, chat, std::vector<uint32_t>(agentic.begin(), agentic.begin() + 3000),
                                                   std::vector<uint32_t>(agentic.end() - 200, agentic.end())};
  l0::Context card0(0);
  l0::Context card1(card0, 1);
  const uint32_t chunk = 2048;   // the tp chunk below 8k prompts (TpEngine::chunk_rows)
  // T1: a request alone
  const auto plain = [](Tp& e, uint32_t next) {
    std::vector<uint32_t> out{next};
    for (uint32_t i = 0; i < 24; ++i) out.push_back(next = e.append(next));
    return out;
  };
  const auto rounds = [](Tp& e, uint32_t next) {
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < 6; ++i) next = e.step_drafted(next, 3, out);
    out.push_back(next);
    return out;
  };
  std::vector<uint32_t> want_plain, want_rounds;
  std::vector<std::vector<uint32_t>> alone(4);   // T3's references: each prompt's one-row steps
  {
    Tp e(card0, card1, checkpoint, kCap, draft, chunk, kv8);
    want_plain = plain(e, e.prefill(code, chunk));
    if (draft) {
      e.reset();
      want_rounds = rounds(e, e.prefill(code, chunk));
    }
    for (uint32_t s = 0; s < 4; ++s) {
      e.reset();
      uint32_t next = e.prefill(prompts[s], chunk);
      alone[s].push_back(next);
      for (uint32_t i = 0; i < 16; ++i) alone[s].push_back(next = lone_step(e, next));
    }
  }
  Tp e(card0, card1, checkpoint, runtime::PoolShape{4, 16, kCap}, draft, chunk, kv8);
  CHECK(e.slots() == 4 && e.batched_draft() == draft);
  e.select(2);
  CHECK(plain(e, e.prefill(code, chunk)) == want_plain);
  if (draft) {
    e.reset();
    CHECK(rounds(e, e.prefill(code, chunk)) == want_rounds);
  }
  std::printf("T1: request 2 alone: %zu plain ids%s, today's tp engine's\n", want_plain.size(),
              draft ? " and 6 drafted rounds at K 3" : "");
  e.reset();

  // T2: the cards' page tables after each pool operation
  e.select(0);
  (void)e.prefill(prompts[2], chunk);   // 3,000 positions: two pages
  same_tables(e, "a prompt");
  CHECK(e.pages_held(0) == 2);
  CHECK(e.share_page(1, 0, 0));
  same_tables(e, "a shared page");
  e.select(1);
  CHECK(e.take_pages(runtime::kKvPage + 1));   // request 1 writes from position 0: its shared page made its own
  same_tables(e, "a write into a shared page");
  CHECK(e.pages_held(1) == 2);
  // a restore into a shared page from below the request's restored position makes the page its own
  {
    e.select(0);
    std::vector<std::byte> state(e.state_bytes()), kv(e.kv_bytes(3000));
    e.save_state(state.data());
    e.save_kv(0, 3000, kv.data());
    e.select(2);
    CHECK(e.share_page(2, 0, 0));
    e.load_state(state.data(), 3000);
    e.load_kv(0, 3000, kv.data());
    const auto t = e.page_table(0);
    const uint32_t cap_pages = runtime::kv_pages(kCap);
    CHECK(t[2 * cap_pages] != t[0]);
    same_tables(e, "a restore into a shared page");
    e.reset();
  }
  e.select(0);
  e.reset();
  same_tables(e, "a reset");
  e.select(1);
  e.reset();
  same_tables(e, "the second reset");
  CHECK(e.pages_free() == e.kv_pool_pages());
  std::puts("T2: the cards' page tables equal after a prompt, a shared page, its write and the resets");

  // T3: four requests at once
  std::vector<std::vector<uint32_t>> got(4);
  for (uint32_t s = 0; s < 4; ++s) {
    e.select(s);
    got[s].push_back(e.prefill(prompts[s], chunk));
  }
  uint32_t row_steps = 0;
  for (uint32_t i = 0; i < 16; ++i) {
    std::vector<Tp::RowRun> runs;
    std::vector<uint32_t> drafts(4, 0);
    for (uint32_t s = 0; s < 4; ++s) {
      Tp::RowRun r{s, {got[s].back()}};
      if (draft) {   // each request's own pass: its first draft verified beside its anchor
        e.select(s);
        drafts[s] = e.propose(got[s].back(), 1)[0];
        r.ids.push_back(drafts[s]);
      }
      runs.push_back(r);
    }
    const auto ids = e.verify_rows(runs);   // both cards' ids equal, or it throws
    ++row_steps;
    std::vector<uint32_t> row(ids.begin(), ids.end());
    e.select(i % 4);   // the scheduler's pages for a request's next step, its runs not yet committed (SlotsEngineT)
    CHECK(e.take_pages(e.pos() + 2 * ri::kRows));
    uint32_t r0 = 0;
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      uint32_t keep = 1;
      if (draft && row[r0] == drafts[s]) keep = 2;   // the draft accepted: its row's id follows
      got[s].push_back(row[r0]);
      if (keep == 2) got[s].push_back(row[r0 + 1]);
      e.commit(keep);
      r0 += uint32_t(runs[s].ids.size());
    }
  }
  for (uint32_t s = 0; s < 4; ++s) {
    const size_t n = std::min(got[s].size(), alone[s].size());
    const size_t part = std::mismatch(got[s].begin(), got[s].begin() + n, alone[s].begin()).first - got[s].begin();
    std::printf("T3: request %u: %zu ids in row steps, %s\n", s, got[s].size(),
                part == n ? "its one-row steps' ids" : ("parting from its one-row steps at id " + std::to_string(part)).c_str());
    CHECK(part >= 1);   // the prompt's first id is the request's own
  }
  std::printf("T3: four requests in %u row steps, both cards' ids equal every step\n", row_steps);

  // T6: the 16-row step
  CHECK(e.max_rows() == 16);
  for (uint32_t s = 0; s < 4; ++s) {
    e.select(s);
    e.reset();
    got[s] = {e.prefill(prompts[s], chunk)};
  }
  for (uint32_t i = 0; i < 6; ++i) {
    std::vector<Tp::RowRun> runs;
    for (uint32_t s = 0; s < 4; ++s) {
      Tp::RowRun r{s, {got[s].back()}};
      e.select(s);
      std::vector<uint32_t> d(3, got[s].back());
      if (draft) {
        const auto p = e.propose(got[s].back(), 3);
        d.assign(p.begin(), p.begin() + 3);
      }
      for (const uint32_t id : d) r.ids.push_back(id);
      runs.push_back(r);
    }
    const auto ids = e.verify_rows(runs);   // both cards' ids equal, or it throws
    CHECK(ids.size() == 16);
    std::vector<uint32_t> row(ids.begin(), ids.end());
    uint32_t r0 = 0;
    for (uint32_t s = 0; s < 4; ++s) {
      uint32_t acc = 1;
      while (acc < 4 && runs[s].ids[acc] == row[r0 + acc - 1]) ++acc;
      got[s].insert(got[s].end(), runs[s].ids.begin() + 1, runs[s].ids.begin() + acc);
      got[s].push_back(row[r0 + acc - 1]);
      e.select(s);
      e.commit(acc);
      r0 += 4;
    }
  }
  for (uint32_t s = 0; s < 4; ++s) {
    const size_t n = std::min(got[s].size(), alone[s].size());
    const size_t part = std::mismatch(got[s].begin(), got[s].begin() + n, alone[s].begin()).first - got[s].begin();
    std::printf("T6: request %u: %zu ids in 16-row steps, %s\n", s, got[s].size(),
                part == n ? "its one-row steps' ids" : ("parting from its one-row steps at id " + std::to_string(part)).c_str());
    CHECK(part >= 1);
  }
  std::puts("T6: four requests in 16-row steps, both cards' ids equal every step");
  if (draft) {   // T7: the batched draft against each request's own
    CHECK(e.batched_draft());
    std::vector<uint32_t> anchors(4);
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      e.reset();
      anchors[s] = e.prefill(prompts[s], chunk);
    }
    for (const float T : {0.f, 0.7f}) {
      std::vector<Tp::DraftRun> runs;
      for (const uint32_t s : {1u, 0u, 3u, 2u}) runs.push_back({s, anchors[s], T, 1000003ull * (s + 1)});
      e.draft_rows(runs);   // both cards' drafts equal, or it throws
      std::vector<std::vector<uint32_t>> batched(4);
      std::vector<std::vector<float>> logits(4);
      constexpr size_t n = (ri::kRows - 1) * runtime::dflash::DFlashDraftOut::kTopK;
      for (uint32_t s = 0; s < 4; ++s) {
        e.select(s);
        const auto& o = e.draft_out();
        batched[s].assign(o.ids, o.ids + ri::kRows - 1);
        const auto* unary = reinterpret_cast<const float*>(o.unary);
        logits[s].assign(unary, unary + n);
      }
      for (uint32_t s = 0; s < 4; ++s) {
        e.select(s);
        const auto own = e.propose(anchors[s], ri::kRows - 1, T, 1000003ull * (s + 1));
        uint32_t same = 0;
        for (uint32_t j = 0; j < ri::kRows - 1; ++j) same += own[j] == batched[s][j];
        const auto* unary = reinterpret_cast<const float*>(e.draft_out().unary);
        float worst = 0.f;
        for (size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(unary[i] - logits[s][i]));
        std::printf("T7: T %.1f request %u: %u of 7 drafts its own draft's, the candidates' logits within %g\n", T, s,
                    same, worst);
        CHECK(own[0] == batched[s][0] && worst < 1.f);
      }
    }
    std::puts("T7: the batched draft of four requests on both cards: each request's first draft its own draft's");
    // T8: the server's flow (cli::SlotsEngineT, greedy, K 3): request 0's prompt and one lone round, its commit
    // deferred; request 1's prompt to its last id and that id through the split-last replay (a one-row verify); then
    // request 0's lone rounds - its ids as alone (its deferred commit made before request 1's verify rewrites the step
    // scratch the commit reads) - and both requests in row steps with the batched draft, both cards' drafts equal
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      e.reset();
    }
    {
      const server::Sampling greedy;
      std::mt19937_64 rng;
      const auto rounds_of = [&](cli::SlotsEngineT<Tp>& se, const std::vector<uint32_t>& slots, uint32_t n) {
        std::vector<std::vector<uint32_t>> out(slots.size());
        for (uint32_t i = 0; i < n; ++i) {
          std::vector<server::BatchEngineIface::SpecRow> rows;
          for (const uint32_t s : slots) rows.push_back({s, &greedy, &rng, 3});
          const auto runs = se.step_spec(rows);
          for (size_t r = 0; r < slots.size(); ++r) out[r].insert(out[r].end(), runs[r].begin(), runs[r].end());
        }
        return out;
      };
      const auto& p0 = prompts[0];
      const auto& p1 = prompts[1];
      std::vector<uint32_t> alone0;
      {
        cli::SlotsEngineT<Tp> se(e, D::vocab_used, 7, false, false, Tp::kMaxRows, true);
        se.prefill({{0, p0.data(), uint32_t(p0.size()), true}});
        alone0 = rounds_of(se, {0}, 4)[0];
        se.reset(0);
      }
      cli::SlotsEngineT<Tp> se(e, D::vocab_used, 7, false, false, Tp::kMaxRows, true);
      se.prefill({{0, p0.data(), uint32_t(p0.size()), true}});
      auto got0 = rounds_of(se, {0}, 1)[0];
      se.prefill({{1, p1.data(), uint32_t(p1.size()) - 1, false}});
      server::BatchEngineIface::Chunk last{1, p1.data() + p1.size() - 1, 1, true};
      last.replay = true;
      se.prefill({last});
      const auto more = rounds_of(se, {0}, 3)[0];
      got0.insert(got0.end(), more.begin(), more.end());
      CHECK(got0 == alone0);
      const auto both = rounds_of(se, {0, 1}, 8);   // the engine throws where the cards' drafts differ
      std::printf("T8: request 0's %zu ids in lone rounds around request 1's split-last replay its own alone, then %zu "
                  "and %zu ids in 8 row steps\n", got0.size(), both[0].size(), both[1].size());
      se.reset(0);
      se.reset(1);
    }
  }
  // R1 / R2: several requests' prompts in one call of two chunks (prefill_runs): one run is prefill(); two requests'
  // last 700 ids and four requests' last 256 together - each request's next ids against its own prefill of the same
  // cuts, both cards' first ids equal (the engine holds them), the part reported.
  {
    const auto follow = [&](Tp& en, uint32_t next) { return draft ? rounds(en, next) : plain(en, next); };
    std::vector<std::vector<uint32_t>> prompts;   // 2,000-id windows of the agentic prompt (code / chat are shorter)
    for (size_t at : {0, 3000, 6000, 9000}) prompts.emplace_back(agentic.begin() + at, agentic.begin() + at + 2000);
    for (uint32_t q = 0; q < 4; ++q) {
      e.select(q);
      e.reset();
    }
    e.select(1);
    const uint32_t a = e.prefill(prompts[0], chunk);
    const auto fa = follow(e, a);
    e.select(1);
    e.reset();
    const runtime::inkling2::Engine::PrefillRunIn one{1, prompts[0].data(), uint32_t(prompts[0].size()), true};
    e.prefill_runs({&one, 1});
    const uint32_t b = e.prefill_head(1);
    const auto fb = follow(e, b);
    CHECK(a == b && fa == fb);
    std::puts("R1: one run is prefill(): the same ids");
    for (const auto& [n, tail] : {std::pair<uint32_t, uint32_t>{2, 700}, std::pair<uint32_t, uint32_t>{4, 256}}) {
      std::vector<std::vector<uint32_t>> head(n), last(n), ref(n);
      for (uint32_t q = 0; q < n; ++q) {
        head[q].assign(prompts[q].begin(), prompts[q].end() - tail);
        last[q].assign(prompts[q].end() - tail, prompts[q].end());
        e.select(q);
        e.reset();
        e.prefill(head[q], chunk);
        ref[q] = follow(e, e.prefill(last[q], chunk));
      }
      std::vector<runtime::inkling2::Engine::PrefillRunIn> in;
      for (uint32_t q = 0; q < n; ++q) {
        e.select(q);
        e.reset();
        e.prefill(head[q], chunk);
        in.push_back({q, last[q].data(), tail, true});
      }
      e.prefill_runs(in);
      std::vector<uint32_t> first(n);
      for (uint32_t q = 0; q < n; ++q) first[q] = e.prefill_head(q);
      for (uint32_t q = 0; q < n; ++q) {
        e.select(q);
        const auto got = follow(e, first[q]);
        size_t i = 0;
        while (i < got.size() && i < ref[q].size() && got[i] == ref[q][i]) ++i;
        std::printf("R2: %u runs of %u, request %u: %zu of %zu ids equal its prefill alone\n", n, tail, q, i,
                    ref[q].size());
        CHECK(i > 0);   // the first id its own; a later part is the pass's rounding (reported)
      }
    }
    for (uint32_t q = 0; q < 4; ++q) {
      e.select(q);
      e.reset();
    }
  }

  // T5: a row step the pool cannot cover: request A's run takes the last free page, request C's needs one more - the
  // step is refused with both cards' pools and tables alike and every card on the request selected before
  for (uint32_t s = 0; s < 4; ++s) {
    e.select(s);
    e.reset();
  }
  {
    std::vector<uint32_t> filler;
    while (filler.size() < 16000) filler.insert(filler.end(), agentic.begin(), agentic.end());
    const auto take = [&](uint32_t s, uint32_t n) {
      e.select(s);
      return e.prefill(std::vector<uint32_t>(filler.begin(), filler.begin() + n), chunk);
    };
    const uint32_t a = take(0, 2048), b = take(1, 16000), c = take(2, 6 * runtime::kKvPage);
    (void)b;
    CHECK(e.pages_free() == 1);
    e.select(3);
    std::vector<Tp::RowRun> runs{{0, {a}}, {2, {c}}};
    bool refused = false;
    try {
      (void)e.verify_rows(runs);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    CHECK(refused);
    same_tables(e, "a refused row step");
    CHECK(e.card(0).pages_free() == e.card(1).pages_free());
    CHECK(e.selected() == 3 && e.card(1).selected() == 3);
  }
  std::puts("T5: a row step the pool cannot cover leaves both cards' pools alike and the selection as it was");

  // T4: a failed crossing with several requests: every step fails until every request is reset, then the engine
  // runs as before
  for (uint32_t s = 0; s < 4; ++s) {
    e.select(s);
    e.reset();
  }
  const auto clean_run = [&] {
    e.select(0);
    std::vector<uint32_t> out{e.prefill(code, chunk)};
    for (uint32_t i = 0; i < 8; ++i) out.push_back(e.append(out.back()));
    return out;
  };
  const auto clean = clean_run();
  e.reset();
  e.select(1);
  (void)e.prefill(chat, chunk);
  e.select(0);
  const uint32_t first = e.prefill(code, chunk);
  e.drop_next(1);
  const auto throws = [&](const std::function<void()>& f) {
    try {
      f();
    } catch (const std::runtime_error&) {
      return true;
    }
    return false;
  };
  CHECK(throws([&] { (void)e.append(first); }));
  e.reset();   // request 0 alone: request 1's state is lost too, the engine stays failed
  CHECK(throws([&] { (void)e.prefill(code, chunk); }));
  e.select(1);
  e.reset();
  for (uint32_t s = 2; s < 4; ++s) {
    e.select(s);
    e.reset();
  }
  CHECK(clean_run() == clean);
  std::puts("T4: a failed crossing fails every step until every request is reset; then the same ids as before");
  std::puts("inkling2_tp_pool_test OK");
  return 0;
}
