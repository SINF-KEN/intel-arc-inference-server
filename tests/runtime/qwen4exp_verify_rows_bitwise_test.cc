// on the card: Qwen4-35B-A3B on one card (or a qwen4_exp model under tp), a verified row's bits do not depend on the
// list that computes it. Greedy speculative decoding is then lossless: its text is the plain greedy text.
//
// The model as b70-decode and b70-serve load it for a greedy request (cli::qwen4exp::settle with the drafter given, the
// int8 head, the default KV cache and host experts). Per prompt (code, prose, cjk; and a 4,096-id one):
//   the plain run - an engine without the drafter: the prompt prefilled, then `--steps` plain steps (the decode list,
//     Qwen4ExpEngine::generate); each step's logits row and argmax;
//   the drafter's engine (the model loaded again, the drafter beside it): S0 = the prompt prefilled, then for every list
//     width M = 1..max_draft() + 1 (1: verify(0), its plain step; 2..4 the verify lists, 5..8 the 8-row lists) the plain
//     run's ids walked M at a time - verify(M - 1) with the plain run's next M - 1 ids as the drafts, commit(M - 1) -
//     and every row's logits and argmax must equal the plain step's at that position, bit for bit.
//
// usage: qwen4exp_verify_rows_bitwise_test <checkpoint> <drafter> [one|tp] [--steps N (256)]
//        [--prompts code,prose,cjk,long4k] [--weights-cache DIR]
// diagnosis: --dump (one card: where a parting row first parts); --self (the reference the drafter's engine's own
// verify(0) steps, one load); --force-linear gemv|smallm, --per-row-moe (one card: the verify lists' capture options)
// SKIP (77) when the checkpoint or the drafter is missing, or tp without two cards.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "check.h"
#include "cli/hardware_gate.h"
#include "cli/qwen4exp_decode.h"
#include "cli/qwen4exp_dflash.h"
#include "golden_common.h"
#include "loader/flash_next_dflash.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/qwen4exp_rig.h"

namespace {
namespace rq = runtime::qwen4exp;
namespace cq = cli::qwen4exp;
using Ids = std::vector<uint32_t>;

uint64_t row_hash(const float* row, size_t n) {   // FNV-1a over the row's bytes
  const auto* p = reinterpret_cast<const uint8_t*>(row);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n * 4; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

struct Ref {
  Ids g;                    // g[0] = the pending id after the prefill, g[i + 1] = step i's argmax
  std::vector<uint64_t> h;  // step i's logits row
};

template <class E>
Ref plain(E& e, const Ids& prompt, uint32_t steps) {
  e.reset();
  e.prefill(prompt);
  Ref r;
  r.g.push_back(e.pending());
  for (uint32_t i = 0; i < steps; ++i) {
    e.generate(1);
    const std::vector<float> row = e.read_logits();
    r.h.push_back(row_hash(row.data(), row.size()));
    r.g.push_back(e.pending());
  }
  return r;
}

// A session snapshot: the state (with the drafter's ring), KV [0, pos) and the pending id.
template <class E>
struct Snap {
  std::vector<uint8_t> st, kv;
  uint32_t pos, pending;
  explicit Snap(E& e) : st(e.state_bytes()), kv(std::max(size_t(1), e.kv_bytes(e.pos()))), pos(e.pos()), pending(e.pending()) {
    e.save_state(st.data());
    e.save_kv(0, pos, kv.data());
  }
  void restore(E& e) const {
    e.load_state(st.data(), pos);
    e.load_kv(0, pos, kv.data());
    e.set_token(pending);
  }
};

struct Walk {
  uint32_t rows = 0, bad_h = 0, bad_id = 0, first = UINT32_MAX;
};

template <class E>
Walk walk(E& e, const Snap<E>& s0, const Ref& ref, uint32_t M, std::vector<float>& buf) {
  s0.restore(e);
  Walk w;
  const size_t vocab = e.model().desc.vocab;
  for (uint32_t i = 0; i + M <= ref.h.size(); i += M) {
    for (uint32_t r = 1; r < M; ++r) e.set_draft_input(r - 1, ref.g[i + r]);
    e.verify(M - 1);
    e.read_logits_into(buf.data(), M);
    const uint32_t* ids = e.verify_ids();
    for (uint32_t r = 0; r < M; ++r) {
      ++w.rows;
      const bool dh = row_hash(buf.data() + r * vocab, vocab) != ref.h[i + r], di = ids[r] != ref.g[i + r + 1];
      w.bad_h += dh;
      w.bad_id += di;
      if ((dh || di) && w.first == UINT32_MAX) w.first = i + r;
    }
    e.commit(M - 1, ref.g[i + M]);
  }
  return w;
}

// diagnosis (one card): at the first differing step s of width M, the plain verify(0) at s against the M-row list's row
// at s, both from the plain steps' state (S0, then plain steps up to the list's first row) - the first combine (walk
// order) after which H parts (Qwen4ExpEngine::verify_h, the 2..4-row lists), the first layer whose route row (the router's experts and weights) and the first
// QSA layer whose selection parts.
void dump(rq::Qwen4ExpEngine& e, const Snap<rq::Qwen4ExpEngine>& s0, const Ref& ref, uint32_t M, uint32_t s) {
  const model::Qwen4ExpDesc& d = e.model().desc;
  struct Rows {
    std::vector<uint32_t> routes;                   // [layers][32]
    std::vector<std::vector<uint32_t>> selections;  // per QSA layer
    std::vector<uint16_t> h;                        // [combines][hc_n] (2..4-row lists)
  };
  const size_t hc = d.hc_n();
  const auto run = [&](uint32_t from, uint32_t k, uint32_t row) {
    s0.restore(e);
    for (uint32_t i = 0; i < from; ++i) {
      e.verify(0);
      e.commit(0, ref.g[i + 1]);
    }
    for (uint32_t r = 1; r <= k; ++r) e.set_draft_input(r - 1, ref.g[from + r]);
    Rows o;
    if (k <= rq::kMaxDraft) {
      const std::vector<uint16_t> h = e.verify_h(k);
      for (uint32_t c = 0; c < rq::kHTapCombines; ++c)
        o.h.insert(o.h.end(), h.begin() + (size_t(c) * (k + 1) + row) * hc, h.begin() + (size_t(c) * (k + 1) + row + 1) * hc);
    } else {
      e.verify(k);
    }
    const std::vector<uint32_t> all = e.read_verify_routes();
    for (uint32_t l = 0; l < d.layers; ++l)
      o.routes.insert(o.routes.end(), all.begin() + (size_t(l) * (k + 1) + row) * 32,
                      all.begin() + (size_t(l) * (k + 1) + row + 1) * 32);
    for (uint32_t l = 0; l < d.layers; ++l)
      if (d.is_qsa(l)) o.selections.push_back(e.read_verify_selection(l, row));
    return o;
  };
  const uint32_t g0 = s - s % M, row = s - g0;
  const Rows a = run(s, 0, 0), b = run(g0, M - 1, row);
  int route = -1, sel = -1, hl = -1;
  for (uint32_t c = 0; c < rq::kHTapCombines && hl < 0 && !b.h.empty(); ++c)
    if (!std::equal(a.h.begin() + c * hc, a.h.begin() + (c + 1) * hc, b.h.begin() + c * hc)) hl = int(c);
  for (uint32_t l = 0; l < d.layers && route < 0; ++l)
    if (!std::equal(a.routes.begin() + l * 32, a.routes.begin() + (l + 1) * 32, b.routes.begin() + l * 32)) route = int(l);
  for (size_t i = 0; i < a.selections.size() && sel < 0; ++i)
    if (a.selections[i] != b.selections[i]) sel = int(i);
  std::printf("    dump M %u step %u (row %u): H first parts after combine #%d, route rows at layer %d, selections at QSA "
              "layer #%d (-1: none)\n", M, s, row, hl, route, sel);
}

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  std::stringstream in(s);
  for (std::string t; std::getline(in, t, ',');) v.push_back(t);
  return v;
}

template <class E>
bool spec_walks(E& e, const std::vector<std::pair<std::string, Ids>>& prompts, const std::vector<Ref>& refs, bool diag) {
  std::vector<float> buf(size_t(rq::kDfRows) * e.model().desc.vocab);
  bool ok = true;
  for (size_t p = 0; p < prompts.size(); ++p) {
    e.reset();
    e.prefill(prompts[p].second);
    const Snap<E> s0(e);
    if (s0.pending != refs[p].g[0]) {
      std::printf("  %-6s the prefill's pending id %u, the plain engine's %u\n", prompts[p].first.c_str(), s0.pending,
                  refs[p].g[0]);
      ok = false;
      continue;
    }
    for (uint32_t M = 1; M <= e.max_draft() + 1; ++M) {
      const Walk w = walk(e, s0, refs[p], M, buf);
      const bool same = w.bad_h == 0 && w.bad_id == 0;
      std::printf("  %-6s M %u %3u rows: ", prompts[p].first.c_str(), M, w.rows);
      if (same)
        std::printf("bitwise the plain steps\n");
      else
        std::printf("%u logits rows and %u ids differ, the first at step %u (position %u)\n", w.bad_h, w.bad_id, w.first,
                    s0.pos + w.first);
      ok &= same;
      if constexpr (std::is_same_v<E, rq::Qwen4ExpEngine>)
        if (diag && !same && M > 1) dump(e, s0, refs[p], M, w.first);
    }
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <checkpoint> <drafter> [one|tp] [--steps N] [--prompts a,b] [--weights-cache DIR]\n",
                 argv[0]);
    return 2;
  }
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  loader::DraftFormat f{};
  std::optional<loader::DFlashCheckpoint> ck;
  try {
    ck.emplace(loader::flash_next::open(argv[2], f));
  } catch (const std::exception& ex) {
    std::printf("SKIP: the drafter: %s\n", ex.what());
    return 77;
  }
  std::string mode = "one";
  uint32_t steps = 256;
  std::vector<std::string> names{"code", "prose", "cjk", "long4k"};
  cq::DecodeArgs a;
  bool diag = false, self = false;
  runtime::CaptureOptions cap;   // diagnosis, one card: the verify lists' --force-linear gemv|smallm, --per-row-moe
  for (int i = 3; i < argc; ++i) {
    const std::string s = argv[i];
    if (s == "one" || s == "tp") mode = s;
    else if (s == "--dump") diag = true;
    else if (s == "--self") self = true;
    else if (s == "--per-row-moe") cap.force_per_row_moe = true;
    else if (s == "--force-linear" && i + 1 < argc)
      cap.force_linear = std::string(argv[++i]) == "gemv" ? runtime::LinearForce::Gemv : runtime::LinearForce::SmallM;
    else if (i + 1 >= argc) throw std::runtime_error("option " + s + " needs a value");
    else if (s == "--steps") steps = uint32_t(std::stoul(argv[++i]));
    else if (s == "--prompts") names = split(argv[++i]);
    else if (s == "--weights-cache") a.weights_cache = argv[++i];
    else throw std::runtime_error("unknown option " + s);
  }
  a.path = snap;
  a.pipe.mode = mode == "tp" ? cli::Parallel::Tp : cli::Parallel::One;
  a.lm_head = loader::LmHeadForm::Int8;
  a.prefill = true;
  a.max_len = cli::MaxLenArg{false, 16384};
  const model::Qwen4ExpDesc full = cq::checkpoint_desc(a.path, a.kv8, a.pf_int8());
  const model::DFlashTargetShape shape{full.name, full.layers, full.hidden, full.vocab};
  loader::flash_next::check(*ck, shape);
  a.dflash = ck->desc();
  a.df_format = f;
  a.cards = mode == "one" ? 1 : cli::hardware_gate().cards;
  if (a.cards < 2 && mode != "one") {
    std::printf("SKIP: two cards\n");
    return 77;
  }
  std::vector<std::pair<std::string, Ids>> prompts;
  for (const std::string& n : names) {
    Ids ids;
    if (n == "long4k") {
      ids = golden::read_ids("tests/golden/prompts/long32k.ids");
      ids.resize(4096);
    } else {
      ids = golden::read_ids("tests/golden/prompts/" + n + ".ids");
    }
    CHECK(!ids.empty());
    prompts.emplace_back(n, std::move(ids));
  }
  const loader::Q4PleHost ple(loader::q4_ple_dir(snap));
  auto c0 = std::make_unique<l0::Context>(0u);
  auto c1 = mode == "one" ? nullptr : std::make_unique<l0::Context>(*c0, 1u);
  std::vector<l0::Context*> ctx = {c0.get()};
  if (c1) ctx.push_back(c1.get());
  const std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), (c1 ? c1 : c0)->memory_bytes()};
  const cq::Settled s = cq::settle(full, a, dev, a.path, &ple);
  const auto load = [&] {
    loader::Q4LoadedModel m = loader::load_qwen4exp(ctx, a.path, s.max_len, s.placement, a.lm_head, 0, false,
                                                    s.tier ? &*s.tier : nullptr, s.tier1 ? &*s.tier1 : nullptr,
                                                    s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(), a.weights_cache);
    m.desc.seqs = s.desc.seqs;
    return m;
  };
  std::printf("qwen4exp verify rows bitwise: %s, %s, max_len %u, the drafter %s (%s), %u plain steps a prompt\n",
              full.name.c_str(), mode.c_str(), s.max_len, argv[2], loader::draft_format_name(f), steps);

  // the plain run: the decode list, no drafter
  std::vector<Ref> refs;
  if (!self) {
    loader::Q4LoadedModel model = load();
    if (mode == "tp") {
      rq::Qwen4ExpTpEngine e(*c0, *c1, std::move(model), s.max_len, {}, a.host_experts);
      e.prepare_prefill();
      for (const auto& p : prompts) refs.push_back(plain(e, p.second, steps));
    } else {
      rq::Qwen4ExpEngine e(*c0, std::move(model), s.max_len, false, {}, {}, a.host_experts);
      e.prepare_prefill();
      for (const auto& p : prompts) refs.push_back(plain(e, p.second, steps));
    }
  }
  // the drafter's engine: every list width against the plain run
  bool ok;
  loader::Q4LoadedModel model = load();
  cq::Q4Drafter drafter(ctx, model, a.pipe.tp(),
                        loader::load_drafter(cq::Q4Drafter::card(ctx, a.pipe.tp()), argv[2], shape,
                                             *model.parts[0].embed, f),
                        s.max_len, ck->desc().max_k());
  if (mode == "tp") {
    rq::Qwen4ExpTpEngine e(*c0, *c1, std::move(model), s.max_len, {}, a.host_experts, &drafter.d);
    drafter.attach(e, ctx, s.max_len);
    e.prepare_prefill();
    if (self)
      for (const auto& p : prompts) refs.push_back(plain(e, p.second, steps));
    ok = spec_walks(e, prompts, refs, diag);
  } else {
    rq::Qwen4ExpEngine e(*c0, std::move(model), s.max_len, false, {}, cap, a.host_experts, &drafter.d);
    drafter.attach(e, ctx, s.max_len);
    e.prepare_prefill();
    if (self)
      for (const auto& p : prompts) refs.push_back(plain(e, p.second, steps));
    ok = spec_walks(e, prompts, refs, diag);
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
