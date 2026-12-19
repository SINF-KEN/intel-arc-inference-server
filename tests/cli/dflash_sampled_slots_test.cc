// cli::SlotsEngineT's batched DFlash step with SAMPLED requests, over a mock pool engine (Inkling's traits, the real
// per-request adapter): the ids a request emits are distributed as a plain sampled step's, whatever the drafter
// proposes. The mock target's next-id logits depend on the last consumed id only, so the emitted stream is a Markov
// chain whose transition row after id a is server::filter_probs(row a, the request's Sampling); the mock drafter
// walks like df_select.cl on the host - Gumbel-argmax of scores / T over 16 candidates keyed by (seed, position, id),
// argmax at T == 0 - and writes the readback server::dflash_q reads. Needs a Level Zero context for the pinned rows;
// no kernel runs.
//   D1  four requests in one row step - T 0.6 / top-k 20 / top-p 0.95, T 1.0 / min-p 0.05, greedy, T 1.3 / top-k 3 -
//       each request's transitions a -> b match its own filtered row (chi-square), the greedy one is the argmax;
//   D2  the walk is called at each request's own temperature (0 for the greedy one) with its request's key (the
//       target's draws use the same one), and every row step drafts every request;
//   D3  one request alone (its adapter's own rounds) emits the same ids as in D1's row steps.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <inplace_vector>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "cli/slots_engine.h"
#include "l0/context.h"
#include "server/spec_accept.h"

namespace {
using D = model::Inkling2Desc;
constexpr uint32_t kRows = 8, kStepRows = 16, kStates = 8, kFirst = 100;

double gammq(double a, double x) {   // Numerical Recipes gammq, as dflash_accept_test's
  if (x <= 0) return 1.0;
  const double gln = std::lgamma(a);
  if (x < a + 1) {
    double ap = a, sum = 1.0 / a, del = sum;
    for (int n = 0; n < 1000; ++n) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (std::fabs(del) < std::fabs(sum) * 1e-15) break;
    }
    return 1.0 - sum * std::exp(-x + a * std::log(x) - gln);
  }
  double b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
  for (int i = 1; i < 1000; ++i) {
    const double an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (std::fabs(d) < 1e-300) d = 1e-300;
    c = b + an / c;
    if (std::fabs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1) < 1e-15) break;
  }
  return std::exp(-x + a * std::log(x) - gln) * h;
}

// The target: the logits row after consuming id a, on the ids kFirst .. kFirst + kStates - 1 (the rest at -1000).
const std::vector<float>& target_row(uint32_t a) {
  static const std::vector<std::vector<float>> rows = [] {
    std::vector<std::vector<float>> r(kStates, std::vector<float>(D::vocab_used, -1000.0f));
    for (uint32_t s = 0; s < kStates; ++s)
      for (uint32_t t = 0; t < kStates; ++t) r[s][kFirst + t] = float(2.2 * std::sin(1.7 * s + 2.3 * t));
    return r;
  }();
  return rows[a % kStates];
}
uint32_t target_argmax(uint32_t a) {
  const auto& r = target_row(a);
  return uint32_t(std::max_element(r.begin(), r.end()) - r.begin());
}

double hash_uniform(uint64_t seed, uint32_t pos, uint32_t id) {   // (0, 1), a function of (seed, position, id)
  uint64_t z = seed + 0x9E3779B97F4A7C15ull * (uint64_t(pos) << 32 | id);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return (double(z >> 11) + 0.5) * 0x1p-53;
}

struct MockInk {
  static constexpr uint32_t kBlock = 2048, kMaxRows = kRows;
  using BlockHook = std::function<void(uint32_t, bool)>;
  struct RowRun {
    uint32_t slot;
    std::inplace_vector<uint32_t, kRows> ids;
  };
  struct DraftRun {
    uint32_t slot, anchor;
    float temperature = 0.f;
    uint64_t seed = 0;
  };
  struct Seq {
    std::vector<uint32_t> h;          // committed ids
    std::vector<uint32_t> verified;   // the last verify's ids, uncommitted
    runtime::dflash::DFlashDraftOut out{};
    uint32_t cur[kRows] = {};
  };
  explicit MockInk(l0::Context& c, uint32_t n) : ctx(c), seqs(n), want_t(n, 0.f), want_seed(n, 0) {}
  l0::Context& ctx;
  std::vector<Seq> seqs;
  uint32_t cur = 0;
  std::vector<uint32_t> row_ids, row_pred, row_last;
  uint64_t row_steps = 0, lone_verifies = 0;
  // what the walks were called with
  std::vector<float> want_t;                  // the temperature each slot's walk must be called at
  std::vector<uint64_t> want_seed;            // the key each slot's sampled walks must be called with
  uint64_t walks = 0, sampled_walks = 0, wrong_seeds = 0, wrong_t = 0;
  std::map<uint32_t, uint64_t> walks_of;     // by slot

  // the drafter, as df_select.cl walks: 16 candidates a row (the last one never drawn: -inf), scores that follow
  // the previous id and the target's rows loosely, Gumbel-argmax of scores / T keyed by (seed, position, candidate id)
  // at T > 0, argmax at T == 0
  void draft(uint32_t slot, uint32_t anchor, float T, uint64_t seed) {
    Seq& q = seqs[slot];
    ++walks;
    ++walks_of[slot];
    if (T != want_t[slot]) ++wrong_t;
    if (T > 0.f) {
      ++sampled_walks;
      if (seed != want_seed[slot]) ++wrong_seeds;
    }
    const uint32_t pos = uint32_t(q.h.size());
    q.out = {};
    q.out.k = kRows - 1;
    uint32_t prev = anchor;
    for (uint32_t j = 0; j + 1 < kRows; ++j) {
      uint32_t best = 0;
      double bv = -INFINITY;
      for (uint32_t c = 0; c < 16; ++c) {
        const uint32_t id = kFirst + c;
        const float s = c == 15 ? -INFINITY
                                : float((c < kStates ? 0.7 * target_row(prev)[id] : 0.0) +
                                        0.9 * std::cos(0.9 * prev + 1.3 * c + 0.5 * j));
        q.out.cand[j][c] = id;
        q.out.scores[j][c] = s;
        double x = double(s);
        if (T > 0.f) x = x / double(T) - std::log(-std::log1p(-hash_uniform(seed, pos + j + (1u << 30), id)));
        if (x > bv) {
          bv = x;
          best = c;
        }
      }
      prev = q.out.cand[j][best];
      q.out.ids[j] = q.cur[1 + j] = prev;
      q.out.chosen[j] = best;
    }
  }
  std::vector<uint32_t> predict(std::span<const uint32_t> ids) const {
    std::vector<uint32_t> p;
    for (uint32_t id : ids) p.push_back(target_argmax(id));
    return p;
  }
  Seq& s() { return seqs[cur]; }
  std::span<const uint32_t> verify(std::span<const uint32_t> ids, bool = false) {
    ++lone_verifies;
    s().verified.assign(ids.begin(), ids.end());
    row_last.assign(ids.begin(), ids.end());
    row_pred = predict(ids);
    return row_pred;
  }
  void commit(uint32_t rows) {
    CHECK(rows >= 1 && rows <= s().verified.size());
    s().h.insert(s().h.end(), s().verified.begin(), s().verified.begin() + rows);
    s().verified.clear();
  }
  uint32_t append(uint32_t id) {
    const auto p = verify({&id, 1})[0];
    commit(1);
    return p;
  }
  uint32_t prefill(std::span<const uint32_t> ids, uint32_t) {
    s().h.insert(s().h.end(), ids.begin(), ids.end());
    return target_argmax(s().h.back());
  }
  void read_logits(uint32_t r, std::span<float> out) {
    const auto& row = target_row(row_last.at(r));
    std::copy(row.begin(), row.end(), out.begin());
  }
  void read_prefill_logits(std::span<float> out) {
    const auto& row = target_row(s().h.back());
    std::copy(row.begin(), row.end(), out.begin());
  }
  uint32_t head_id() { return target_argmax(s().h.back()); }
  std::span<const uint32_t> propose(uint32_t anchor, uint32_t count, float T = 0.f, uint64_t seed = 0) {
    draft(cur, anchor, T, seed);
    return {s().cur + 1, count};
  }
  const runtime::dflash::DFlashDraftOut& draft_out() const { return seqs[cur].out; }
  uint32_t step_drafted(uint32_t, uint32_t, std::vector<uint32_t>&) { throw std::logic_error("not served"); }
  void reset() { s() = Seq{}; }
  void set_media(std::shared_ptr<const runtime::PromptMedia>) {}   // text requests only
  uint32_t position() const { return uint32_t(seqs[cur].h.size()); }
  uint32_t max_len() const { return 1u << 30; }
  bool drafter() const { return true; }
  bool dflash() const { return true; }
  uint64_t packed_draft_key() const { return 0; }
  bool kv8() const { return false; }
  size_t state_bytes() const { return 0; }
  size_t kv_bytes(uint32_t) const { return 0; }
  void save_state(void*) {}
  void load_state(const void*, uint32_t) {}
  void save_kv(uint32_t, uint32_t, void*) {}
  void load_kv(uint32_t, uint32_t, const void*) {}
  void set_block_hook(BlockHook) {}
  uint32_t slots() const { return uint32_t(seqs.size()); }
  void select(uint32_t slot) { cur = slot; }
  uint32_t max_rows() const { return kStepRows; }
  uint32_t max_draft() const { return kRows - 1; }
  uint32_t slot_len(uint32_t) const { return max_len(); }
  uint32_t pos() const { return position(); }
  uint32_t max_verify_k() const { return kRows - 1; }
  uint32_t kv_pool_pages() const { return 0; }
  uint32_t pages_free() const { return 0; }
  uint32_t pages_held(uint32_t) const { return 0; }
  bool take_pages(uint32_t) { return true; }
  bool share_page(uint32_t, uint32_t, uint32_t) { return false; }
  uint32_t prefill_rows() const { return 4096; }
  l0::Context& context() { return ctx; }
  bool batched_draft() const { return true; }
  void draft_rows(std::span<const DraftRun> runs) {
    for (const DraftRun& r : runs) draft(r.slot, r.anchor, r.temperature, r.seed);
  }
  std::span<const uint32_t> verify_rows(std::span<const RowRun> runs) {
    ++row_steps;
    for (Seq& q : seqs) CHECK(q.verified.empty());   // every request's last run committed (the engine's rule)
    size_t rows = 0;
    for (const RowRun& r : runs) rows += r.ids.size();
    if (rows < 2 || rows > max_rows()) throw std::invalid_argument("verify_rows: a row step carries 2..16 rows");
    row_ids.clear();
    row_last.clear();
    for (const RowRun& r : runs) {
      Seq& q = seqs[r.slot];
      q.verified.assign(r.ids.begin(), r.ids.end());
      const auto p = predict(q.verified);
      row_ids.insert(row_ids.end(), p.begin(), p.end());
      row_last.insert(row_last.end(), r.ids.begin(), r.ids.end());
    }
    return row_ids;
  }
  void read_row_logits(uint32_t row, std::span<float> out) {
    const auto& r = target_row(row_last.at(row));
    std::copy(r.begin(), r.end(), out.begin());
  }
};

}  // namespace

namespace cli {
template <> struct SlotsTraits<MockInk> : InklingSlotsTraits<MockInk> {};
}  // namespace cli

namespace {

server::Sampling sampled(float T, uint32_t top_k, float top_p, uint64_t seed) {
  server::Sampling s;
  s.greedy = false;
  s.temperature = T;
  s.top_k = top_k;
  s.top_p = top_p;
  s.seed = seed;
  s.has_seed = true;
  return s;
}

using Stream = std::vector<uint32_t>;

// Each transition a -> b of the stream against the filtered row a: chi-square over the row's support; a greedy
// request's every transition is the argmax.
void check_stream(const Stream& ids, const server::Sampling& s, const char* what) {
  std::vector<std::vector<uint64_t>> n(kStates, std::vector<uint64_t>(kStates, 0));
  for (size_t i = 0; i + 1 < ids.size(); ++i) {
    CHECK(ids[i] >= kFirst && ids[i] < kFirst + kStates && ids[i + 1] >= kFirst && ids[i + 1] < kFirst + kStates);
    ++n[ids[i] - kFirst][ids[i + 1] - kFirst];
  }
  double worst = 1.0;
  uint32_t rows = 0;
  for (uint32_t a = 0; a < kStates; ++a) {
    uint64_t total = 0;
    for (uint64_t c : n[a]) total += c;
    if (s.greedy) {
      for (uint32_t b = 0; b < kStates; ++b) CHECK(n[a][b] == 0 || kFirst + b == target_argmax(kFirst + a));
      continue;
    }
    if (total < 300) continue;   // a state this request rarely reaches
    ++rows;
    const server::FilteredProbs f = server::filter_probs(target_row(kFirst + a).data(), D::vocab_used, s);
    double chi2 = 0;
    int bins = 0;
    for (uint32_t b = 0; b < kStates; ++b) {
      const double p = f.prob(kFirst + b);
      if (p == 0) {
        CHECK(n[a][b] == 0);
        continue;
      }
      const double e = p * double(total);
      chi2 += (double(n[a][b]) - e) * (double(n[a][b]) - e) / e;
      ++bins;
    }
    const double pv = bins > 1 ? gammq(0.5 * (bins - 1), 0.5 * chi2) : 1.0;
    worst = std::min(worst, pv);
    if (pv < 0.05) {
      std::printf("  state %u: n %llu chi2 %.1f p %.4f; observed/expected:", a, (unsigned long long)total, chi2, pv);
      for (uint32_t b = 0; b < kStates; ++b) std::printf(" %llu/%.0f", (unsigned long long)n[a][b], f.prob(kFirst + b) * double(total));
      std::printf("\n");
    }
  }
  CHECK(s.greedy || rows >= 3);
  std::printf("%s: %zu ids, worst per-row chi-square p-value %.4f\n", what, ids.size(), worst);
  CHECK(worst >= 1e-3);
}

}  // namespace

int main() {
  l0::Context ctx(0);
  // (a presence or frequency penalty makes a request's next row depend on its whole output, not the last id: its
  // exactness is spec_accept_test's)
  server::Sampling min_p_request = sampled(1.0f, 0, 1.0f, 44);
  min_p_request.min_p = 0.05f;
  const server::Sampling cfg[4] = {sampled(0.6f, 20, 0.95f, 11), min_p_request, server::Sampling{},
                                   sampled(1.3f, 3, 1.0f, 33)};
  const char* name[4] = {"T 0.6 top-k 20 top-p 0.95", "T 1.0 min-p 0.05", "greedy", "T 1.3 top-k 3"};
  const uint32_t iters = 2500;

  // D1 / D2: four requests, every step one batched row step
  std::vector<Stream> out(4);
  {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
    std::vector<uint32_t> prompt{5, 6, 7, kFirst + 1};
    for (uint32_t s = 0; s < 4; ++s) {
      e.prefill({{s, prompt.data(), uint32_t(prompt.size()), true}});
      m.want_t[s] = cfg[s].greedy ? 0.f : server::dflash_temperature(cfg[s]);
      m.want_seed[s] = cfg[s].seed;
    }
    std::mt19937_64 unused;
    for (uint32_t i = 0; i < iters; ++i) {
      std::vector<server::BatchEngineIface::SpecRow> rows;
      for (uint32_t s = 0; s < 4; ++s) rows.push_back({s, &cfg[s], &unused, 3});
      const auto runs = e.step_spec(rows);
      for (uint32_t s = 0; s < 4; ++s) out[s].insert(out[s].end(), runs[s].begin(), runs[s].end());
    }
    CHECK(m.row_steps == iters && e.batched_steps() == iters && m.lone_verifies == 0);
    for (uint32_t s = 0; s < 4; ++s) check_stream(out[s], cfg[s], name[s]);
    std::printf("D1: four requests' row steps: each request's ids follow its own filtered rows\n");
    CHECK(m.walks == uint64_t(4) * iters && m.sampled_walks == uint64_t(3) * iters);
    for (uint32_t s = 0; s < 4; ++s) CHECK(m.walks_of[s] == iters);
    CHECK(m.wrong_t == 0 && m.wrong_seeds == 0);
    std::printf("D2: %llu walks at each request's own temperature, %llu sampled ones with their request's key\n",
                (unsigned long long)m.walks, (unsigned long long)m.sampled_walks);
  }
  // D3: one request alone
  {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
    std::vector<uint32_t> prompt{5, 6, 7, kFirst + 1};
    e.prefill({{0, prompt.data(), uint32_t(prompt.size()), true}});
    m.want_t[0] = server::dflash_temperature(cfg[0]);
    m.want_seed[0] = cfg[0].seed;
    std::mt19937_64 unused;
    Stream alone;
    for (uint32_t i = 0; i < iters; ++i) {
      const auto runs = e.step_spec({{0, &cfg[0], &unused, 3}});
      alone.insert(alone.end(), runs[0].begin(), runs[0].end());
    }
    CHECK(m.row_steps == 0 && m.wrong_t == 0 && m.wrong_seeds == 0);
    check_stream(alone, cfg[0], name[0]);
    const size_t n = std::min(alone.size(), out[0].size());
    CHECK(n > 0 && std::equal(alone.begin(), alone.begin() + n, out[0].begin()));
    std::printf("D3: one request alone: its ids follow its filtered rows, the same %zu ids as beside three others\n", n);
  }
  std::printf("dflash_sampled_slots_test OK\n");
  return 0;
}
