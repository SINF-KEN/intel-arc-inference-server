// Host-only: sampling with the DFlash drafter. The drafter's walk draws each draft from q = softmax(scores / T) over
// its row's 16 candidates (df_select.cl's Gumbel-argmax, its noise murmur3(key, p + j + 2^30, id)); the target keeps
// a draft where its own keyed draw at that row (server::draw: the same noise) picks it, so the emitted ids are the
// plain steps' whatever the drafts were.
//
//   1. dflash_q: the softmax at T over the candidates (a -inf or NaN score is q = 0, never drawn), sums to 1;
//      dflash_temperature mirrors filter_probs' T (<= 0 is 1.0).
//   2. Sampled: 10^6 keys (drafts from the walk, kept by the target's draws) - every emitted id is the plain step's
//      draw at its row, the first emitted token is distributed as the filtered p_0 and the second, given d_1 was kept,
//      as p_1 (chi-square p-value >= 0.01), unfiltered and at top-k 12 / top-p 0.8 / T 0.7; p puts real mass outside
//      the candidates. The walk shares the target's noise, so a draft is kept far more often than an independent
//      draw from q would be.
//   3. p with no mass on any candidate: every draft refused, the output p's.
//   4. The same key gives the same accept / next sequence, another key another.
//   5. DSpine's rows (scores in the raw row's units, ~rms times its logits): drafts drawn as its walk draws them
//      (Gumbel-argmax over score / rms / T), the first and second emitted tokens chi-square against the filtered
//      p_0 / p_1 as in 2.
//   6. A draft tree of deterministic nodes (accept_sampled_tree): three children at the anchor, two under the first,
//      one under that - over 10^6 keys the first emitted token chi-square against the filtered p_0, the second given
//      the first child taken against p of its row, the third given the path anchor -> child -> grandchild against p of
//      the grandchild's row; at top-k 12 / top-p 0.8 / T 0.7, and with a repetition penalty (each row filtered over
//      the pending id and its path's ids).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "server/spec_accept.h"

namespace {

using server::Sampling;

double gammq(double a, double x) {   // Numerical Recipes gammq, as spec_accept_test's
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

double chi2_pvalue(const std::vector<uint64_t>& counts, const server::FilteredProbs& f, const std::string& what) {
  uint64_t n = 0;
  for (uint64_t c : counts) n += c;
  double chi2 = 0;
  int bins = 0;
  for (uint32_t id = 0; id < counts.size(); ++id) {
    const double p = f.prob(id);
    if (p == 0) {
      CHECK(counts[id] == 0);
      continue;
    }
    const double e = p * double(n);
    chi2 += (double(counts[id]) - e) * (double(counts[id]) - e) / e;
    ++bins;
  }
  const double pv = bins > 1 ? gammq(0.5 * (bins - 1), 0.5 * chi2) : 1.0;
  std::printf("%s: n %llu, bins %d, chi2 %.2f, p-value %.4f\n", what.c_str(), (unsigned long long)n, bins, chi2, pv);
  return pv;
}

std::vector<float> random_rows(uint32_t rows, uint32_t v, uint64_t seed, float scale) {
  std::mt19937_64 g(seed);
  std::normal_distribution<float> nd(0.0f, scale);
  std::vector<float> out(size_t(rows) * v);
  for (float& x : out) x = nd(g);
  return out;
}

// A draft row as the drafter writes it: 16 distinct candidates (the drafter's top-16 of a noisy copy of p's
// logits, so they overlap p's mass without covering it) and their selector scores.
struct DraftRow {
  uint32_t cand[16];
  float scores[16];
};
DraftRow draft_row(const float* p_row, uint32_t V, uint64_t seed) {
  std::mt19937_64 g(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<std::pair<float, uint32_t>> s(V);
  for (uint32_t id = 0; id < V; ++id) s[id] = {p_row[id] + nd(g), id};
  std::sort(s.begin(), s.end(), [](auto a, auto b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
  DraftRow r{};
  for (uint32_t c = 0; c < 16; ++c) {
    r.cand[c] = s[c].second;
    r.scores[c] = s[c].first;
  }
  return r;
}
// The walk's draw at row j of a round whose pending id sits at n (df_select.cl): argmax over the candidates of
// score / rms / T plus the keyed Gumbel noise at n + j.
uint32_t walk(const DraftRow& row, float rms, float T, server::Noise n, uint32_t j) {
  uint32_t best = 0;
  float bv = -INFINITY;
  for (uint32_t c = 0; c < 16; ++c) {
    const float u = server::noise_uniform(n.key, n.pos + j + server::kNoiseSalt, row.cand[c]);
    const float x = (row.scores[c] / rms) / T - std::log(-std::log1p(-u));
    if (x > bv) {
      bv = x;
      best = c;
    }
  }
  return row.cand[best];
}

void q_case() {
  const uint32_t cand[16] = {9, 3, 7, 1, 0, 2, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15};
  float sc[16];
  for (int i = 0; i < 16; ++i) sc[i] = 2.0f - 0.25f * float(i);
  sc[5] = -INFINITY;
  sc[6] = NAN;
  const server::SparseQ q = server::dflash_q(cand, sc, 16, 0.7f);
  double sum = 0, z = 0;
  const double T = double(0.7f);   // the float temperature, as the walk and dflash_q see it
  for (int i = 0; i < 16; ++i)
    if (i != 5 && i != 6) z += std::exp(double(sc[i]) / T);
  for (uint32_t i = 0; i < q.n; ++i) sum += q.probs[i];
  CHECK(q.n == 16 && std::fabs(sum - 1.0) < 1e-12);
  CHECK(std::fabs(q.prob(9) - std::exp(2.0 / T) / z) < 1e-12);
  CHECK(q.prob(cand[5]) == 0.0 && q.prob(cand[6]) == 0.0 && q.prob(99) == 0.0);
  Sampling s;
  s.greedy = false;
  s.temperature = 0.0f;
  CHECK(server::dflash_temperature(s) == 1.0f);
  s.temperature = 0.6f;
  CHECK(server::dflash_temperature(s) == 0.6f);
  std::printf("dflash_q: softmax at T over 16 candidates, -inf / NaN scores q = 0, sum 1\n");
}

// The sampled check over 1e6 keys.
void chi_square_case(const Sampling& s, const char* name) {
  constexpr uint32_t V = 50, K = 2;
  constexpr int kDraws = 1000000;
  const std::vector<float> p = random_rows(K + 1, V, 11, 1.5f);
  const float T = server::dflash_temperature(s);
  server::SparseQ q[K];
  DraftRow rows[K];
  for (uint32_t i = 0; i < K; ++i) {
    rows[i] = draft_row(p.data() + i * V, V, 100 + i);
    q[i] = server::dflash_q(rows[i].cand, rows[i].scores, 16, T);
  }
  // p puts real mass outside the candidates (else the case would not test the drafts the target never keeps); the
  // chance an independent draw from q would be kept: sum over the candidates of q * p
  const server::FilteredProbs f0 = server::filter_probs(p.data(), V, s), f1 = server::filter_probs(p.data() + V, V, s);
  double independent = 0;
  for (uint32_t i = 0; i < K; ++i) {
    const server::FilteredProbs f = server::filter_probs(p.data() + i * V, V, s);
    double outside = 0;
    for (size_t r = 0; r < f.ids.size(); ++r)
      if (q[i].prob(f.ids[r]) == 0) outside += f.probs[r] / f.mass;
    std::printf("%s: row %u p mass outside the 16 candidates %.3f\n", name, i, outside);
    if (!s.greedy && s.top_k == 0) CHECK(outside > 0.05);
  }
  double best = 0;
  for (uint32_t c = 0; c < 16; ++c) {
    independent += q[0].probs[c] * f0.prob(q[0].ids[c]);
    best += std::min(q[0].probs[c], f0.prob(q[0].ids[c]));
  }
  std::vector<uint64_t> first(V, 0), second(V, 0);
  uint64_t kept = 0;
  for (int it = 0; it < kDraws; ++it) {
    const server::Noise n{2026u + uint64_t(it), 40};
    uint32_t d[K];
    for (uint32_t i = 0; i < K; ++i) d[i] = walk(rows[i], 1.0f, T, n, i);
    const server::AcceptResult r = server::accept_sampled(p.data(), d, K, V, V, s, n);
    CHECK(r.accepted <= K && r.next_token < V);
    const uint32_t t0 = r.accepted >= 1 ? d[0] : r.next_token;
    CHECK_EQ(t0, server::draw(f0, n));
    ++first[t0];
    kept += r.accepted >= 1;
    if (r.accepted >= 1) {
      const uint32_t t1 = r.accepted >= 2 ? d[1] : r.next_token;
      CHECK_EQ(t1, server::draw(f1, n.at(1)));
      ++second[t1];
    }
  }
  std::printf("%s: d_1 kept %.4f (an independent draw from q: %.4f, at best %.4f)\n", name, double(kept) / kDraws,
              independent, best);
  CHECK(double(kept) / kDraws > independent);
  CHECK(chi2_pvalue(first, f0, std::string(name) + " first token vs p_0") >= 0.01);
  CHECK(chi2_pvalue(second, f1, std::string(name) + " second | d_1 kept vs p_1") >= 0.01);
}

void no_candidate_case() {
  constexpr uint32_t V = 50;
  Sampling s;
  s.greedy = false;
  s.top_k = 0;
  s.top_p = 1.0f;
  s.temperature = 1.0f;
  const std::vector<float> p = random_rows(2, V, 5, 1.0f);
  const DraftRow row = draft_row(p.data(), V, 9);
  // p with no mass on any candidate: every draft refused, the output p's
  std::vector<float> pz(2 * V);
  for (uint32_t id = 0; id < V; ++id) pz[id] = p[id];
  for (uint32_t c = 0; c < 16; ++c) pz[row.cand[c]] = -INFINITY;
  for (uint32_t id = 0; id < V; ++id) pz[V + id] = p[V + id];
  std::vector<uint64_t> cnt(V, 0);
  for (int it = 0; it < 200000; ++it) {
    const server::Noise n{uint64_t(it), 0};
    const uint32_t d = walk(row, 1.0f, 1.0f, n, 0);
    const server::AcceptResult r = server::accept_sampled(pz.data(), &d, 1, V, V, s, n);
    CHECK(r.accepted == 0 && std::isinf(pz[r.next_token]) == false);
    ++cnt[r.next_token];
  }
  CHECK(chi2_pvalue(cnt, server::filter_probs(pz.data(), V, s), "no candidate in p's support: output vs p") >= 0.01);
}

void key_case() {
  constexpr uint32_t V = 50, K = 3;
  Sampling s;
  s.greedy = false;
  const std::vector<float> p = random_rows(K + 1, V, 41, 1.2f);
  DraftRow rows[K];
  for (uint32_t i = 0; i < K; ++i) rows[i] = draft_row(p.data() + i * V, V, 50 + i);
  auto run = [&](uint64_t key) {
    std::vector<uint32_t> out;
    for (uint32_t it = 0; it < 1000; ++it) {
      const server::Noise n{key, it * 4};
      uint32_t d[K];
      for (uint32_t i = 0; i < K; ++i) d[i] = walk(rows[i], 1.0f, 1.0f, n, i);
      const server::AcceptResult r = server::accept_sampled(p.data(), d, K, V, V, s, n);
      out.push_back(r.accepted);
      out.push_back(r.next_token);
    }
    return out;
  };
  CHECK(run(99) == run(99));
  CHECK(run(99) != run(100));
}

}  // namespace

void dspine_case() {
  constexpr uint32_t V = 50, K = 2;
  constexpr int kDraws = 1000000;
  constexpr float kRms[K] = {873.0f, 412.5f};
  Sampling s;
  s.greedy = false;
  s.top_k = 12;
  s.top_p = 0.8f;
  s.temperature = 0.7f;
  const std::vector<float> p = random_rows(K + 1, V, 13, 1.5f);
  const float T = server::dflash_temperature(s);
  DraftRow rows[K];
  for (uint32_t i = 0; i < K; ++i) {
    rows[i] = draft_row(p.data() + i * V, V, 200 + i);
    for (float& x : rows[i].scores) x *= kRms[i];   // the raw row's units
  }
  std::vector<uint64_t> first(V, 0), second(V, 0);
  uint64_t accepted = 0;
  for (int it = 0; it < kDraws; ++it) {
    const server::Noise n{2027u + uint64_t(it), 12};
    uint32_t d[K];
    for (uint32_t i = 0; i < K; ++i) d[i] = walk(rows[i], kRms[i], T, n, i);
    const server::AcceptResult r = server::accept_sampled(p.data(), d, K, V, V, s, n);
    accepted += r.accepted;
    ++first[r.accepted >= 1 ? d[0] : r.next_token];
    if (r.accepted >= 1) ++second[r.accepted >= 2 ? d[1] : r.next_token];
  }
  std::printf("DSpine rows (rms %.1f, %.1f): %.4f drafts accepted\n", double(kRms[0]), double(kRms[1]),
              double(accepted) / (double(kDraws) * K));
  CHECK(chi2_pvalue(first, server::filter_probs(p.data(), V, s), "DSpine first token vs p_0") >= 0.01);
  CHECK(chi2_pvalue(second, server::filter_probs(p.data() + V, V, s), "DSpine second | d_1 kept vs p_1") >= 0.01);
}
void tree_case(float penalty) {
  constexpr uint32_t V = 50, kRows = 7;
  constexpr int kDraws = 1000000;
  constexpr uint32_t x = 3;   // the pending id
  Sampling s;
  s.greedy = false;
  s.top_k = 12;
  s.top_p = 0.8f;
  s.temperature = 0.7f;
  s.repetition_penalty = penalty;
  const std::vector<float> p = random_rows(kRows, V, 31, 0.6f);   // flat enough that the filter keeps several ids a row
  // rows 1..3 under the anchor, 4..5 under row 1, 6 under row 4; the nodes are their row's likeliest ids and one
  // the filter drops (row 3)
  const uint8_t parent[kRows] = {0, 0, 0, 0, 1, 1, 4};
  uint32_t id[kRows] = {x};
  const auto order = [&](uint32_t r) {
    std::vector<uint32_t> o(V);
    for (uint32_t i = 0; i < V; ++i) o[i] = i;
    std::sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return p[r * V + a] > p[r * V + b]; });
    return o;
  };
  const std::vector<uint32_t> o0 = order(0), o1 = order(1), o4 = order(4);
  id[1] = o0[0], id[2] = o0[1], id[3] = o0[V - 1], id[4] = o1[1], id[5] = o1[0], id[6] = o4[0];
  const auto filtered = [&](uint32_t r, std::vector<uint32_t> tail) {
    return server::filter_probs(p.data() + r * V, V, s, penalty != 1.0f ? std::span<const uint32_t>(tail)
                                                                         : std::span<const uint32_t>{});
  };
  std::vector<uint64_t> first(V, 0), second(V, 0), third(V, 0);
  uint64_t deep = 0;
  const server::FilteredProbs f0 = filtered(0, {x});
  for (int it = 0; it < kDraws; ++it) {
    const server::Noise n{1004245u + uint64_t(it) * 0x9E3779B97F4A7C15ull, 30};
    const server::TreeAcceptResult r =
        server::accept_sampled_tree(p.data(), kRows, parent, id, V, V, s, n, x);
    std::vector<uint32_t> out;
    for (size_t d = 1; d < r.path.size(); ++d) out.push_back(id[r.path[d]]);
    out.push_back(r.next_token);
    CHECK_EQ(out[0], server::draw(f0, n));   // the plain step's draw at the anchor's row
    ++first[out[0]];
    if (r.path.size() >= 2 && r.path[1] == 1) ++second[out[1]];
    if (r.path.size() >= 3 && r.path[1] == 1 && r.path[2] == 4) ++third[out[2]];
    deep += r.path.size() - 1;
  }
  const std::string tag = penalty != 1.0f ? " (repetition penalty)" : "";
  std::printf("draft tree of %u nodes%s: %.4f nodes accepted a walk\n", kRows - 1, tag.c_str(), double(deep) / kDraws);
  CHECK(chi2_pvalue(first, filtered(0, {x}), "tree first token vs p_0" + tag) >= 0.01);
  CHECK(chi2_pvalue(second, filtered(1, {x, id[1]}), "tree second | row 1 taken vs p_1" + tag) >= 0.01);
  CHECK(chi2_pvalue(third, filtered(4, {x, id[1], id[4]}), "tree third | rows 1, 4 taken vs p_4" + tag) >= 0.01);
}

int main() {
  q_case();
  dspine_case();
  tree_case(1.0f);
  tree_case(1.3f);
  Sampling s;
  s.greedy = false;
  s.top_k = 0;
  s.top_p = 1.0f;
  s.temperature = 1.0f;
  chi_square_case(s, "unfiltered");
  s.top_k = 12;
  s.top_p = 0.8f;
  s.temperature = 0.7f;
  chi_square_case(s, "top_k 12, top_p 0.8, T 0.7");
  no_candidate_case();
  key_case();
  std::printf("dflash_accept_test OK\n");
  return 0;
}
