#pragma once
// the speculative acceptance rule, on the host.
// Pure functions over logits rows: no device, no Engine, unit-tested by
// tests/server/spec_accept_test.cc.
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "server/deps.h"

namespace server {

// The filter the host sampler applies, shared by
// `sample()` (src/cli/serve_adapters.h) and the acceptance rule so that p and q
// are filtered exactly as a plain sampled step filters its row:
//
// - top-k: the k highest-logit ids among the first `vocab_used` (k = min(top_k, vocab_used); top_k == 0 means no
//   cap), in descending logit order, equal logits by id (a small k in one pass, else `std::partial_sort`). Ids >=
//   vocab_used are never candidates -- that is the vocabulary mask.
// - softmax over exactly those k, at `temperature` (<= 0 treated as 1.0) - of the model's transformed
//   logits when Sampling::logit_mult / softcap say so (e.g.
//   20 tanh(z x 0.196... / 20), fp32, on the k candidates; monotone, so the raw order is kept).
// - top-p: walk the k in probability order, cut after the first prefix whose
//   cumulative mass >= top_p; at least one candidate is always kept.
//
// `probs` are the softmax over the top-k, truncated at the top-p cut and NOT
// renormalised -- exactly the weights `sample()` has always handed to
// `std::discrete_distribution` (so `--spec mtp 0` sampling is bit-for-bit what it was);
// `mass` is their sum. The filtered distribution is probs[i] / mass on ids[i]
// (ids in descending logit order).
struct FilteredProbs {
  std::vector<uint32_t> ids;
  std::vector<double> probs;
  double mass = 0.0;
  // Probability of `id` under the filtered, renormalised distribution; 0 when
  // the filter dropped it.
  double prob(uint32_t id) const;
};
//
// With Sampling::repetition_penalty != 1, presence_penalty or frequency_penalty != 0 the penalties (apply_repetition_penalty,
// then apply_additive_penalties below) go onto a copy of the row first, over `s.seen` and `tail` - the ids consumed
// after the ones `s.seen` holds, i.e. the pending id and the drafts before this row in a speculative iteration. No
// penalty: the row as given, nothing copied. Sampling::min_p then drops the candidates under min_p x the top
// probability, after temperature and before top-p (vLLM's order).
FilteredProbs filter_probs(const float* logits, uint32_t vocab_used, const Sampling& s,
                           std::span<const uint32_t> tail = {});

// A verify row's top candidates read back instead of the whole row (the device's df_candidate top C a row, both
// halves' under tp): row i's `c` ids and their logits at ids[i * c], logits[i * c], in any order, holding the row's
// `cover` best ids below vocab_used by filter_probs' order (larger logit, equal logits by id) - entries at or above
// vocab_used (the kernel's empty places) are skipped.
struct TopRows {
  const uint32_t* ids;
  const float* logits;
  uint32_t c, cover;
};
// Whether the filtered p of a row is exactly filter_probs' from its `cover` best ids: top-k set and at most `cover`,
// no penalty (one can demote a leader and bring in an id from past the candidates). Temperature, min_p, top-p and the
// logit transform read the top-k only.
bool top_rows_exact(const Sampling& s, uint32_t cover);
// filter_probs over one row's `c` candidates: the same ids, probabilities and mass as filter_probs over the whole row,
// bit for bit, whenever top_rows_exact holds for the candidates' cover (the top-k chosen by the same order, the same
// fp32 logits into the same softmax). Throws std::logic_error when fewer than top-k candidates are below vocab_used.
FilteredProbs filter_top(const uint32_t* ids, const float* logits, uint32_t c, uint32_t vocab_used, const Sampling& s);

// Hugging Face's repetition penalty (logits_process.py, RepetitionPenaltyLogitsProcessor) on the host
// logits row, applied BEFORE filter_probs - before temperature, top-k and top-p, HF's order, so the penalty can demote a
// leader out of the top-k: each listed id's logit l becomes `l < 0 ? l * penalty : l / penalty`. The ids are gathered
// first and scattered after, as HF does, so an id listed twice is penalised once. Ids at or above `vocab_used` are
// ignored. A penalty of 1.0 returns without touching the row.
void apply_repetition_penalty(float* logits, uint32_t vocab_used, const std::vector<uint32_t>& ids, float penalty);

// OpenAI's presence and frequency penalties on the host logits row: logit[t] -= presence * (count[t] > 0) + frequency *
// count[t], count[t] being the occurrences of t among the generated ids `seen` counted (SeenIds::add_output) and `tail`
// (generated ids not yet added). The prompt is not counted. Ids at or above `vocab_used` are ignored; both 0 returns
// without touching the row. An exempt penalty (`presence_exempt` / `frequency_exempt`: the server's, with
// SeenIds::exempt_calls) counts the ids outside a tool-call block only (the markers not counted) and is not applied to
// a row whose history (`seen`, then `tail`) ends inside a block; a penalty that is not exempt counts every generated id.
void apply_additive_penalties(float* logits, uint32_t vocab_used, const SeenIds* seen, std::span<const uint32_t> tail,
                              float presence, float frequency, bool presence_exempt = false,
                              bool frequency_exempt = false);

// One draw from the filtered distribution (what `sample()` returns).
uint32_t draw(const FilteredProbs& f, std::mt19937_64& rng);
// A plain step's draw from row i of the candidate rows: the id and RNG use of draw(filter_probs(row)) over the whole row
// (top_rows_exact must hold; filter_top throws otherwise).
uint32_t draw(const TopRows& p, uint32_t i, uint32_t vocab_used, const Sampling& s, std::mt19937_64& rng);

// j drafts kept, then one token from p (the correction on a rejection, the bonus
// when all k are kept). The iteration emits the pending token, d_1 .. d_j, and
// `next_token` becomes the pending token.
struct AcceptResult {
  uint32_t accepted;
  uint32_t next_token;
};

// Greedy: accept d_i while d_i == argmax p_{i-1}; next_token = argmax p_j.
AcceptResult accept_greedy(const uint32_t* verify_argmax, const uint32_t* drafts, uint32_t k);

// Lossless sampling (Leviathan et al. 2023) over the filtered p and q: accept d_i
// with probability min(1, p(d_i) / q(d_i)); on the first rejection sample from
// normalise(max(0, p - q)) (from p if that is all zero, which cannot happen after
// a rejection but is guarded); all k kept: the bonus from p_k.
//
// RNG order: one uniform per draft considered, in order, then
// exactly one draw for the correction/bonus. Throws std::logic_error when q(d_i)
// is 0 (d_i was not sampled from q).
AcceptResult accept_sampled(const float* p_rows /*[k+1][row_stride]*/,
                            const float* q_rows /*[k][row_stride]*/, const uint32_t* drafts,
                            uint32_t k, uint32_t vocab_used, size_t row_stride,
                            const Sampling& s, std::mt19937_64& rng, std::span<const uint32_t> history = {});

// accept_sampled on the candidate rows: the same result and RNG use as over the whole rows (top_rows_exact must hold;
// throws std::logic_error otherwise). The same for accept_point_mass and accept_sparse below.
AcceptResult accept_sampled(const TopRows& p, const float* q_rows /*[k][row_stride]*/, const uint32_t* drafts,
                            uint32_t k, uint32_t vocab_used, size_t row_stride, const Sampling& s,
                            std::mt19937_64& rng);
// ... and the draft head's rows q as candidates too (the MTP head's top C a draft, sample_draft's below).
AcceptResult accept_sampled(const TopRows& p, const TopRows& q, const uint32_t* drafts, uint32_t k,
                            uint32_t vocab_used, const Sampling& s, std::mt19937_64& rng);

// lossless sampling when the drafts are DETERMINISTIC
// (prompt lookup: the proposal is a point mass, q_i = 1 on d_i and 0 elsewhere). The rule
// above with that q: accept d_i with probability min(1, p(d_i) / 1) = p(d_i) (the filtered,
// renormalised p, so 0 when the filter dropped d_i); on the first rejection sample from
// normalise(max(0, p - q)), which is p with d_i removed and renormalised; all k kept: the
// bonus from p_k. The output is distributed exactly as p, whatever the drafts were.
//
// RNG order as accept_sampled's: one uniform per draft considered, in order, then exactly
// one draw for the correction/bonus. No q rows: nothing was sampled to propose.
AcceptResult accept_point_mass(const float* p_rows /*[k+1][row_stride]*/, const uint32_t* drafts,
                               uint32_t k, uint32_t vocab_used, size_t row_stride,
                               const Sampling& s, std::mt19937_64& rng, std::span<const uint32_t> history = {});

AcceptResult accept_point_mass(const TopRows& p, const uint32_t* drafts, uint32_t k, uint32_t vocab_used,
                               const Sampling& s, std::mt19937_64& rng);

// With a penalty, `history` is {x, d_1 .. d_k} (the pending id, then the drafts): row i's penalty covers
// s.seen and history[0 .. i], the ids consumed before the row's own - what a plain step at that position would use.
// Empty history (no penalty): rows are filtered as they are.

// A draft sampled from the head's row q_i, filtered like p (`tail`: the pending id and the drafts before it).
uint32_t sample_draft(const float* q_row, uint32_t vocab_used, const Sampling& s,
                      std::mt19937_64& rng, std::span<const uint32_t> tail = {});
// The same draw from row i of the head's candidate rows: the same id and RNG use (top_rows_exact must hold).
uint32_t sample_draft(const TopRows& q, uint32_t i, uint32_t vocab_used, const Sampling& s, std::mt19937_64& rng);

// --- the DFlash drafter's sparse q --------------
//
// The drafter's walk (df_select.cl) samples draft row j by Gumbel-argmax of scores[j][c] / T over the row's 16
// candidates, i.e. from q_j = softmax(scores[j] / T) on cand[j] and q_j = 0 on every other id. SparseQ is that row;
// a candidate whose score is -inf or NaN has q = 0 (the walk never picks it).
struct SparseQ {
  static constexpr uint32_t kMax = 16;
  uint32_t n = 0;
  uint32_t ids[kMax] = {};
  double probs[kMax] = {};
  double prob(uint32_t id) const;   // q(id): 0 off the candidates
};
SparseQ dflash_q(const uint32_t* cand, const float* scores, uint32_t n, float temperature);
// DSpine's row: its walk draws from softmax(score / rms / T) (df_select.cl DSPINE; rms the row's, DFlashDraftOut::
// pair_rms - the raw row's scores are ~rms times its logits), so q is dflash_q over score / rms.
SparseQ dflash_q(const uint32_t* cand, const float* scores, float rms, uint32_t n, float temperature);
// The temperature the drafter's walk samples at for a sampled request: filter_probs' (T <= 0 is 1.0), so q's
// sharpness follows the request's p.
float dflash_temperature(const Sampling& s);

// lossless rule (accept_sampled) with a sparse q: accept d_i with probability min(1, p(d_i) / q_i(d_i));
// on the first rejection sample from normalise(max(0, p - q_i)) - p's filtered support only (q = 0 off the
// candidates leaves p there whole), from p itself if that is all zero (p == q on the candidates: a rejection then
// came from fp rounding); all k kept: the bonus from p_k. The output is distributed as p whatever q was, as long as
// each d_i was drawn from q_i. Throws std::logic_error when q_i(d_i) = 0 (d_i was not drawn from q_i). RNG order:
// one uniform per draft considered, then exactly one draw for the correction / bonus (the caller's device seed,
// drawn before the drafts, comes first).
AcceptResult accept_sparse(const float* p_rows /*[k+1][row_stride]*/, const SparseQ* q /*[k]*/,
                           const uint32_t* drafts, uint32_t k, uint32_t vocab_used, size_t row_stride,
                           const Sampling& s, std::mt19937_64& rng, std::span<const uint32_t> history = {});
AcceptResult accept_sparse(const TopRows& p, const SparseQ* q, const uint32_t* drafts, uint32_t k, uint32_t vocab_used,
                           const Sampling& s, std::mt19937_64& rng);

// --- a draft tree of deterministic nodes (DSpine's best-first tree, runtime/draft_tree.h) --------------
//
// The point-mass rule down a tree: rows [0, rows) of the verify, row 0 the anchor, row r's node `id[r]` a child of
// row parent[r] < r. At a row the children are tried in row order: child c accepted with p_res(c), p_res the row's
// filtered p with the children already tried removed and renormalised; none accepted: one draw from the rest (from p
// itself if the tried children held all of it); a leaf: the bonus from its row. The emitted id after each row is
// distributed as that row's filtered p, so the output is distributed as the plain steps' whatever the tree was. RNG
// order: one uniform per child tried, in the walk's order, then exactly one draw. Returns the accepted path's rows
// (path[0] = 0) and the next token.
struct TreeAcceptResult {
  std::vector<uint8_t> path;
  uint32_t next_token;
};
// With a penalty, `x` is the pending id: row r's penalty covers s.seen, x and the ids on its path (its own last) - a
// plain step's at that node. Without one the rows are filtered as they are.
TreeAcceptResult accept_point_mass_tree(const float* p_rows /*[rows][row_stride]*/, uint32_t rows, const uint8_t* parent,
                                        const uint32_t* id, uint32_t vocab_used, size_t row_stride, const Sampling& s,
                                        std::mt19937_64& rng, uint32_t x);
TreeAcceptResult accept_point_mass_tree(const TopRows& p, uint32_t rows, const uint8_t* parent, const uint32_t* id,
                                        uint32_t vocab_used, const Sampling& s, std::mt19937_64& rng);

}  // namespace server
