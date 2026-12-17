#include "server/spec_accept.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace server {

double FilteredProbs::prob(uint32_t id) const {
  for (size_t i = 0; i < ids.size(); ++i)
    if (ids[i] == id) return probs[i] / mass;
  return 0.0;
}

namespace {
// filter_probs' part after the top-k: `z_raw` are the logits of f.ids (k of them, in order); the softmax at the
// temperature, min_p and the top-p cut into f.probs and f.mass, f.ids cut with them.
void weigh(FilteredProbs& f, const std::vector<float>& z_raw, const Sampling& s) {
  std::vector<uint32_t>& idx = f.ids;
  const uint32_t k = static_cast<uint32_t>(idx.size());
  const float temperature = s.temperature > 0.0f ? s.temperature : 1.0f;
  // the model's logit transform (Sampling's multiplier and softcap, fp32) on the k candidates only - it
  // is monotone, so the top-k / top-p order by the raw logits is the transformed order. Unset (1, 0): the raw logits,
  // exactly as before.
  const bool shaped = s.softcap > 0.0f || s.logit_mult != 1.0f;
  const auto shape = [&s](float z) {
    const float x = z * s.logit_mult;
    return s.softcap > 0.0f ? s.softcap * std::tanh(x / s.softcap) : x;
  };
  const float top_logit = shaped ? shape(z_raw[0]) : z_raw[0];
  std::vector<double>& probs = f.probs;
  probs.resize(k);
  double sum = 0.0;
  for (uint32_t i = 0; i < k; ++i) {
    const float z = shaped ? shape(z_raw[i]) : z_raw[i];
    probs[i] = std::exp(static_cast<double>((z - top_logit) / temperature));
    sum += probs[i];
  }
  for (double& p : probs) p /= sum;

  // min_p: the candidates are in descending probability, so the ones under min_p x the top's are a suffix; the rest
  // are renormalised before top-p, as vLLM's min_p masks the logits and top-p then reads the softmax of what is left
  if (s.min_p > 0.0f) {
    const double floor = static_cast<double>(s.min_p) * probs[0];
    uint32_t keep = k;
    while (keep > 1 && probs[keep - 1] < floor) --keep;
    if (keep < k) {
      probs.resize(keep);
      idx.resize(keep);
      sum = 0.0;
      for (double p : probs) sum += p;
      for (double& p : probs) p /= sum;
    }
  }

  double cumulative = 0.0;
  uint32_t kept = static_cast<uint32_t>(probs.size());
  const double top_p = std::clamp(static_cast<double>(s.top_p), 0.0, 1.0);
  for (uint32_t i = 0; i < probs.size(); ++i) {
    cumulative += probs[i];
    if (cumulative >= top_p) {
      kept = i + 1;
      break;
    }
  }
  kept = std::max<uint32_t>(kept, 1);
  probs.resize(kept);
  idx.resize(kept);
  f.mass = 0.0;
  for (double p : probs) f.mass += p;
}
}  // namespace

FilteredProbs filter_probs(const float* logits, uint32_t vocab_used, const Sampling& s,
                           std::span<const uint32_t> tail) {
  std::vector<float> penalised;
  if (s.penalised() && (s.seen || !tail.empty())) {
    penalised.assign(logits, logits + vocab_used);
    if (s.repetition_penalty != 1.0f) {
      std::vector<uint32_t> ids;
      if (s.seen) ids = s.seen->distinct();
      ids.insert(ids.end(), tail.begin(), tail.end());
      apply_repetition_penalty(penalised.data(), vocab_used, ids, s.repetition_penalty);
    }
    apply_additive_penalties(penalised.data(), vocab_used, s.seen, tail, s.presence_penalty, s.frequency_penalty,
                             s.presence_exempt, s.frequency_exempt);
    logits = penalised.data();
  }
  const uint32_t k = std::min(s.top_k == 0 ? vocab_used : s.top_k, vocab_used);
  FilteredProbs f;
  std::vector<uint32_t>& idx = f.ids;
  // descending logit, equal logits by id: one order whatever the pass
  const auto before = [logits](uint32_t a, uint32_t b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
  if (uint64_t(k) * 64 <= vocab_used) {
    // a small k (the models' 20-50 of 248k): one pass keeping the best 4k seen, cut to k whenever full - an id at or
    // below the k-th kept logit cannot enter (a later id loses the tie), so nearly every id costs one compare
    idx.reserve(4 * size_t(k));
    bool cut = false;
    float worst = 0.0f;
    for (uint32_t i = 0; i < vocab_used; ++i) {
      if (cut && !(logits[i] > worst)) continue;
      idx.push_back(i);
      if (idx.size() == 4 * size_t(k)) {
        std::nth_element(idx.begin(), idx.begin() + (k - 1), idx.end(), before);
        idx.resize(k);
        worst = logits[*std::min_element(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return before(b, a); })];
        cut = true;
      }
    }
    std::sort(idx.begin(), idx.end(), before);
    if (idx.size() > k) idx.resize(k);
  } else {
    idx.resize(vocab_used);
    for (uint32_t i = 0; i < vocab_used; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), before);
    idx.resize(k);
  }
  std::vector<float> z(k);
  for (uint32_t i = 0; i < k; ++i) z[i] = logits[idx[i]];
  weigh(f, z, s);
  return f;
}

FilteredProbs filter_top(const uint32_t* ids, const float* logits, uint32_t c, uint32_t vocab_used,
                         const Sampling& s) {
  const uint32_t k = std::min(s.top_k == 0 ? vocab_used : s.top_k, vocab_used);
  std::vector<uint32_t> at;   // the candidates' places, in filter_probs' order (descending logit, equal logits by id)
  at.reserve(c);
  for (uint32_t i = 0; i < c; ++i)
    if (ids[i] < vocab_used) at.push_back(i);
  if (at.size() < k)
    throw std::logic_error("server::filter_top: " + std::to_string(at.size()) + " candidates for top-k " +
                           std::to_string(k));
  std::partial_sort(at.begin(), at.begin() + k, at.end(), [&](uint32_t a, uint32_t b) {
    return logits[a] > logits[b] || (logits[a] == logits[b] && ids[a] < ids[b]);
  });
  FilteredProbs f;
  f.ids.resize(k);
  std::vector<float> z(k);
  for (uint32_t i = 0; i < k; ++i) {
    f.ids[i] = ids[at[i]];
    z[i] = logits[at[i]];
  }
  weigh(f, z, s);
  return f;
}

void apply_repetition_penalty(float* logits, uint32_t vocab_used, const std::vector<uint32_t>& ids, float penalty) {
  if (penalty == 1.0f) return;
  std::vector<float> scores;
  scores.reserve(ids.size());
  for (uint32_t id : ids) {
    const float l = id < vocab_used ? logits[id] : 0.0f;
    scores.push_back(l < 0 ? l * penalty : l / penalty);
  }
  for (size_t i = 0; i < ids.size(); ++i)
    if (ids[i] < vocab_used) logits[ids[i]] = scores[i];
}

void apply_additive_penalties(float* logits, uint32_t vocab_used, const SeenIds* seen, std::span<const uint32_t> tail,
                              float presence, float frequency, bool presence_exempt, bool frequency_exempt) {
  using Counts = std::unordered_map<uint32_t, uint32_t>;
  // logit -= p * (count > 0) + f * count over `counts` (null: none) plus the tail's `in_tail`
  const auto penalise = [&](const Counts* counts, const Counts& in_tail, float p, float f) {
    if (p == 0.0f && f == 0.0f) return;
    const auto apply = [&](uint32_t id, uint32_t count) {
      if (id < vocab_used) logits[id] -= p * (count > 0 ? 1.0f : 0.0f) + f * static_cast<float>(count);
    };
    if (counts)
      for (const auto& [id, count] : *counts) {
        const auto t = in_tail.find(id);
        apply(id, count + (t == in_tail.end() ? 0 : t->second));
      }
    for (const auto& [id, count] : in_tail)
      if (!counts || !counts->contains(id)) apply(id, count);
  };
  // without the markers (no SeenIds::exempt_calls) the server's penalty is applied everywhere
  const bool exempt = seen && seen->calls_exempt();
  const float pe = exempt && presence_exempt ? presence : 0.0f, fe = exempt && frequency_exempt ? frequency : 0.0f;
  Counts in_tail;
  for (uint32_t id : tail) ++in_tail[id];
  penalise(seen ? &seen->output_counts() : nullptr, in_tail, presence - pe, frequency - fe);
  if (pe == 0.0f && fe == 0.0f) return;
  // the exempt part: the tail's ids inside a block are not counted, and a row inside one is not penalised
  Counts outside;
  bool in_call = seen->in_call();
  for (uint32_t id : tail)
    if (!seen->call_step(id, in_call)) ++outside[id];
  if (!in_call) penalise(&seen->outside_counts(), outside, pe, fe);
}

uint32_t draw(const FilteredProbs& f, std::mt19937_64& rng) {
  std::discrete_distribution<uint32_t> d(f.probs.begin(), f.probs.end());
  return f.ids[d(rng)];
}

namespace {
// Row i follows the pending id and drafts 1..i: history[0 .. i].
std::span<const uint32_t> row_tail(std::span<const uint32_t> history, uint32_t i) {
  return history.first(std::min<size_t>(history.size(), size_t(i) + 1));
}
}  // namespace

AcceptResult accept_greedy(const uint32_t* verify_argmax, const uint32_t* drafts, uint32_t k) {
  uint32_t j = 0;
  while (j < k && drafts[j] == verify_argmax[j]) ++j;
  return {j, verify_argmax[j]};
}

uint32_t sample_draft(const float* q_row, uint32_t vocab_used, const Sampling& s,
                      std::mt19937_64& rng, std::span<const uint32_t> tail) {
  return draw(filter_probs(q_row, vocab_used, s, tail), rng);
}

namespace {
// The acceptance rules over the target's filtered rows `p(i)` (row i's FilteredProbs): the whole rows' filter_probs or
// the candidate rows' filter_top, one rule and one RNG order either way.
template <class P, class Q>
AcceptResult sampled_rule(const P& p_row, const Q& q_row, const uint32_t* drafts, uint32_t k, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  for (uint32_t i = 0; i < k; ++i) {
    const FilteredProbs p = p_row(i);
    const FilteredProbs q = q_row(i);
    const double qd = q.prob(drafts[i]);
    if (!(qd > 0.0))
      throw std::logic_error("server::accept_sampled: draft " + std::to_string(i) + " (id " +
                             std::to_string(drafts[i]) +
                             ") has q = 0 - drafts must be sampled from q");
    const double pd = p.prob(drafts[i]);
    const double u = uniform(rng);
    if (u < std::min(1.0, pd / qd)) continue;   // accepted with probability min(1, p/q)
    // Rejected: the correction from normalise(max(0, p - q)). Only p's support can
    // carry residual mass.
    std::vector<double> residual(p.ids.size());
    double total = 0.0;
    for (size_t r = 0; r < p.ids.size(); ++r) {
      residual[r] = std::max(0.0, p.probs[r] / p.mass - q.prob(p.ids[r]));
      total += residual[r];
    }
    if (!(total > 0.0)) return {i, draw(p, rng)};   // p == q: cannot follow a rejection
    std::discrete_distribution<uint32_t> d(residual.begin(), residual.end());
    return {i, p.ids[d(rng)]};
  }
  return {k, draw(p_row(k), rng)};
}

template <class P>
AcceptResult sparse_rule(const P& p_row, const SparseQ* q, const uint32_t* drafts, uint32_t k, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  for (uint32_t i = 0; i < k; ++i) {
    const double qd = q[i].prob(drafts[i]);
    if (!(qd > 0.0))
      throw std::logic_error("server::accept_sparse: draft " + std::to_string(i) + " (id " +
                             std::to_string(drafts[i]) +
                             ") has q = 0 - it is not one of the row's candidates the walk could draw");
    const FilteredProbs p = p_row(i);
    const double pd = p.prob(drafts[i]);
    if (uniform(rng) < std::min(1.0, pd / qd)) continue;   // accepted with probability min(1, p/q)
    std::vector<double> residual(p.ids.size());
    double total = 0.0;
    for (size_t r = 0; r < p.ids.size(); ++r) {
      residual[r] = std::max(0.0, p.probs[r] / p.mass - q[i].prob(p.ids[r]));
      total += residual[r];
    }
    if (!(total > 0.0)) return {i, draw(p, rng)};
    std::discrete_distribution<uint32_t> d(residual.begin(), residual.end());
    return {i, p.ids[d(rng)]};
  }
  return {k, draw(p_row(k), rng)};
}

template <class P>
AcceptResult point_mass_rule(const P& p_row, const uint32_t* drafts, uint32_t k, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  for (uint32_t i = 0; i < k; ++i) {
    const FilteredProbs p = p_row(i);
    const double pd = p.prob(drafts[i]);
    if (uniform(rng) < pd) continue;   // accepted with probability p(d_i)
    // Rejected: p without d_i, renormalised (max(0, p - q) with q the point mass on d_i).
    std::vector<double> residual(p.ids.size());
    double total = 0.0;
    for (size_t r = 0; r < p.ids.size(); ++r) {
      residual[r] = p.ids[r] == drafts[i] ? 0.0 : p.probs[r];
      total += residual[r];
    }
    if (!(total > 0.0)) return {i, draw(p, rng)};   // p(d_i) == 1: cannot follow a rejection
    std::discrete_distribution<uint32_t> d(residual.begin(), residual.end());
    return {i, p.ids[d(rng)]};
  }
  return {k, draw(p_row(k), rng)};
}

// row i of the whole rows, its penalty over history[0 .. i]; row i of the candidate rows
auto full_rows(const float* p_rows, uint32_t vocab_used, size_t row_stride, const Sampling& s,
               std::span<const uint32_t> history) {
  return [=, &s](uint32_t i) {
    return filter_probs(p_rows + i * row_stride, vocab_used, s, row_tail(history, i));
  };
}
auto top_rows(const TopRows& p, uint32_t vocab_used, const Sampling& s) {
  if (!top_rows_exact(s, p.cover))
    throw std::logic_error("server: the candidate rows cover " + std::to_string(p.cover) +
                           " ids, the request's top-k is " + std::to_string(s.top_k) +
                           (s.penalised() ? " with a penalty" : ""));
  return [&p, vocab_used, &s](uint32_t i) {
    return filter_top(p.ids + size_t(i) * p.c, p.logits + size_t(i) * p.c, p.c, vocab_used, s);
  };
}
}  // namespace

bool top_rows_exact(const Sampling& s, uint32_t cover) { return !s.penalised() && s.top_k > 0 && s.top_k <= cover; }

AcceptResult accept_sampled(const float* p_rows, const float* q_rows, const uint32_t* drafts,
                            uint32_t k, uint32_t vocab_used, size_t row_stride,
                            const Sampling& s, std::mt19937_64& rng, std::span<const uint32_t> history) {
  return sampled_rule(full_rows(p_rows, vocab_used, row_stride, s, history),
                      full_rows(q_rows, vocab_used, row_stride, s, history), drafts, k, rng);
}

AcceptResult accept_sampled(const TopRows& p, const float* q_rows, const uint32_t* drafts, uint32_t k,
                            uint32_t vocab_used, size_t row_stride, const Sampling& s, std::mt19937_64& rng) {
  return sampled_rule(top_rows(p, vocab_used, s), full_rows(q_rows, vocab_used, row_stride, s, {}), drafts, k, rng);
}

AcceptResult accept_sampled(const TopRows& p, const TopRows& q, const uint32_t* drafts, uint32_t k,
                            uint32_t vocab_used, const Sampling& s, std::mt19937_64& rng) {
  return sampled_rule(top_rows(p, vocab_used, s), top_rows(q, vocab_used, s), drafts, k, rng);
}

uint32_t draw(const TopRows& p, uint32_t i, uint32_t vocab_used, const Sampling& s, std::mt19937_64& rng) {
  return draw(top_rows(p, vocab_used, s)(i), rng);
}

uint32_t sample_draft(const TopRows& q, uint32_t i, uint32_t vocab_used, const Sampling& s, std::mt19937_64& rng) {
  return draw(q, i, vocab_used, s, rng);
}

double SparseQ::prob(uint32_t id) const {
  for (uint32_t i = 0; i < n; ++i)
    if (ids[i] == id) return probs[i];
  return 0.0;
}

SparseQ dflash_q(const uint32_t* cand, const float* scores, uint32_t n, float temperature) {
  if (n > SparseQ::kMax) throw std::invalid_argument("server::dflash_q: more than 16 candidates");
  if (!(temperature > 0.0f)) throw std::invalid_argument("server::dflash_q: the temperature must be > 0");
  SparseQ q;
  q.n = n;
  double mx = -INFINITY;
  for (uint32_t i = 0; i < n; ++i)
    if (std::isfinite(scores[i])) mx = std::max(mx, double(scores[i]) / temperature);
  double z = 0.0;
  for (uint32_t i = 0; i < n; ++i) {
    q.ids[i] = cand[i];
    q.probs[i] = std::isfinite(scores[i]) ? std::exp(double(scores[i]) / temperature - mx) : 0.0;
    z += q.probs[i];
  }
  if (!(z > 0.0)) throw std::invalid_argument("server::dflash_q: no candidate has a finite score");
  for (uint32_t i = 0; i < n; ++i) q.probs[i] /= z;
  return q;
}

SparseQ dflash_q(const uint32_t* cand, const float* scores, float rms, uint32_t n, float temperature) {
  if (n > SparseQ::kMax) throw std::invalid_argument("server::dflash_q: more than 16 candidates");
  float s[SparseQ::kMax];
  for (uint32_t i = 0; i < n; ++i) s[i] = scores[i] / rms;
  return dflash_q(cand, s, n, temperature);
}

float dflash_temperature(const Sampling& s) { return s.temperature > 0.0f ? s.temperature : 1.0f; }

AcceptResult accept_sparse(const float* p_rows, const SparseQ* q, const uint32_t* drafts, uint32_t k,
                           uint32_t vocab_used, size_t row_stride, const Sampling& s, std::mt19937_64& rng,
                           std::span<const uint32_t> history) {
  return sparse_rule(full_rows(p_rows, vocab_used, row_stride, s, history), q, drafts, k, rng);
}

AcceptResult accept_sparse(const TopRows& p, const SparseQ* q, const uint32_t* drafts, uint32_t k, uint32_t vocab_used,
                           const Sampling& s, std::mt19937_64& rng) {
  return sparse_rule(top_rows(p, vocab_used, s), q, drafts, k, rng);
}

AcceptResult accept_point_mass(const float* p_rows, const uint32_t* drafts, uint32_t k,
                               uint32_t vocab_used, size_t row_stride, const Sampling& s,
                               std::mt19937_64& rng, std::span<const uint32_t> history) {
  return point_mass_rule(full_rows(p_rows, vocab_used, row_stride, s, history), drafts, k, rng);
}

AcceptResult accept_point_mass(const TopRows& p, const uint32_t* drafts, uint32_t k, uint32_t vocab_used,
                               const Sampling& s, std::mt19937_64& rng) {
  return point_mass_rule(top_rows(p, vocab_used, s), drafts, k, rng);
}

namespace {
template <class P>
TreeAcceptResult point_mass_tree_rule(const P& p_row, uint32_t rows, const uint8_t* parent, const uint32_t* id,
                                      std::mt19937_64& rng) {
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  TreeAcceptResult out{{0}, 0};
  for (;;) {
    const uint32_t at = out.path.back();
    const FilteredProbs p = p_row(at, out.path);
    std::vector<double> residual(p.probs.begin(), p.probs.end());
    double total = p.mass;
    uint32_t next = 0;
    for (uint32_t c = at + 1; c < rows && next == 0; ++c) {
      if (parent[c] != at) continue;
      const auto hit = std::find(p.ids.begin(), p.ids.end(), id[c]);
      const double w = hit == p.ids.end() ? 0.0 : residual[size_t(hit - p.ids.begin())];
      if (uniform(rng) < (total > 0.0 ? w / total : 0.0)) {
        next = c;
      } else if (w > 0.0) {   // tried: off the rest
        residual[size_t(hit - p.ids.begin())] = 0.0;
        total -= w;
      }
    }
    if (next != 0) {
      out.path.push_back(uint8_t(next));
      continue;
    }
    if (std::none_of(residual.begin(), residual.end(), [](double w) { return w > 0.0; })) {   // the tried held it all
      out.next_token = draw(p, rng);
    } else {
      std::discrete_distribution<uint32_t> d(residual.begin(), residual.end());
      out.next_token = p.ids[d(rng)];
    }
    return out;
  }
}
}  // namespace

TreeAcceptResult accept_point_mass_tree(const float* p_rows, uint32_t rows, const uint8_t* parent, const uint32_t* id,
                                        uint32_t vocab_used, size_t row_stride, const Sampling& s, std::mt19937_64& rng,
                                        uint32_t x) {
  return point_mass_tree_rule(
      [&](uint32_t r, const std::vector<uint8_t>& path) {
        std::vector<uint32_t> tail{x};
        if (s.penalised())
          for (size_t d = 1; d < path.size(); ++d) tail.push_back(id[path[d]]);
        return filter_probs(p_rows + r * row_stride, vocab_used, s, s.penalised() ? std::span<const uint32_t>(tail)
                                                                                  : std::span<const uint32_t>{});
      },
      rows, parent, id, rng);
}

TreeAcceptResult accept_point_mass_tree(const TopRows& p, uint32_t rows, const uint8_t* parent, const uint32_t* id,
                                        uint32_t vocab_used, const Sampling& s, std::mt19937_64& rng) {
  const auto row = top_rows(p, vocab_used, s);
  return point_mass_tree_rule([&](uint32_t r, const std::vector<uint8_t>&) { return row(r); }, rows, parent, id, rng);
}

}  // namespace server
