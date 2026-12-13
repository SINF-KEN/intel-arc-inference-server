#pragma once
// A draft tree for the 16-row tap list, built on the host from DSpine's pairwise table (DFlashDraftOut::pair: row j's
// 16 candidates scored with each of row j - 1's as the sender). A node is a path of candidate indices; its
// log-probability is the sum along the path of the log-softmax over the 16 candidates of its row under its parent's
// candidate as the sender. The tree is the `nodes` most probable nodes, best first (ties: score, row, candidate
// index, then the path - tools/oracle/drafter_replay.py's heap order, which the replay's ids a round were measured
// on), at most `depth` deep. List order: the walk's own chain first (rows 1..d at depth = row, the candidates the walk
// chose - a node in the tree has its parent there, so the chain's nodes are a prefix of it), then the rest in the
// order they were taken. A tree that is a chain is therefore the chain list exactly.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "runtime/control.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/tree_schedule.h"

namespace runtime {

struct DraftTree {
  uint32_t rows = 1;                 // the anchor and its nodes (<= 16)
  uint8_t parent[16] = {}, depth[16] = {}, cand[16] = {};   // row r's parent row, depth, candidate index in its row
  uint32_t id[16] = {};              // row r's draft id (row 0: the anchor)
  double logp[16] = {};              // row r's path log-probability (row 0: 0)
};

// log-softmax of a table row (16 scores) in double; a NaN score is never taken (-inf)
inline void draft_logsoftmax(const float* s, double* out) {
  double mx = -INFINITY;
  for (uint32_t c = 0; c < 16; ++c)
    if (!std::isnan(s[c])) mx = std::max(mx, double(s[c]));
  double sum = 0.0;
  for (uint32_t c = 0; c < 16; ++c)
    if (!std::isnan(s[c])) sum += std::exp(double(s[c]) - mx);
  const double l = mx + std::log(sum);
  for (uint32_t c = 0; c < 16; ++c) out[c] = std::isnan(s[c]) ? -INFINITY : double(s[c]) - l;
}

// row j's log-probabilities under sender s: the walk's scores over the row's rms (dflash_control.h, pair_rms), the
// logits of its normalised row
inline void draft_row_logp(const dflash::DFlashDraftOut& o, uint32_t j, uint32_t s, double* out) {
  float x[16];
  for (uint32_t c = 0; c < 16; ++c) x[c] = o.pair[j][s][c] / o.pair_rms[j];
  draft_logsoftmax(x, out);
}

inline DraftTree draft_tree(const dflash::DFlashDraftOut& o, uint32_t nodes, uint32_t depth) {
  if (nodes < 1 || nodes > 15 || depth < 1 || depth > 15)
    throw std::invalid_argument("draft_tree: 1..15 nodes, 1..15 deep");
  struct Node {
    double s;                     // -log-probability
    uint32_t j, c;                // row (depth - 1), candidate index
    std::vector<uint8_t> key;     // the path's candidate indices
    bool operator<(const Node& b) const {   // the heap's order: smaller first
      if (s != b.s) return s < b.s;
      if (j != b.j) return j < b.j;
      if (c != b.c) return c < b.c;
      return key < b.key;
    }
  };
  double lp[16];
  std::vector<Node> heap;
  draft_row_logp(o, 0, 0, lp);
  for (uint8_t c = 0; c < 16; ++c) heap.push_back({-lp[c], 0, c, {c}});
  std::vector<Node> taken;
  while (!heap.empty() && taken.size() < nodes) {
    const auto it = std::min_element(heap.begin(), heap.end());
    Node n = *it;
    heap.erase(it);
    if (n.j + 1 < depth) {
      draft_row_logp(o, n.j + 1, n.c, lp);
      for (uint8_t c = 0; c < 16; ++c) {
        std::vector<uint8_t> key = n.key;
        key.push_back(c);
        heap.push_back({n.s - lp[c], n.j + 1, c, std::move(key)});
      }
    }
    taken.push_back(std::move(n));
  }
  // the walk's chain first, then the rest in the order taken
  std::vector<uint8_t> chain;
  std::vector<const Node*> order;
  for (uint32_t d = 0; d < depth; ++d) {
    chain.push_back(uint8_t(o.chosen_at(d)));
    const auto hit = std::find_if(taken.begin(), taken.end(), [&](const Node& n) { return n.key == chain; });
    if (hit == taken.end()) break;
    order.push_back(&*hit);
  }
  for (const Node& n : taken)
    if (std::find(order.begin(), order.end(), &n) == order.end()) order.push_back(&n);
  DraftTree t;
  t.id[0] = o.anchor;
  t.rows = uint32_t(order.size()) + 1;
  for (uint32_t r = 1; r < t.rows; ++r) {
    const Node& n = *order[r - 1];
    std::vector<uint8_t> up(n.key.begin(), n.key.end() - 1);
    uint32_t p = 0;
    if (!up.empty())
      for (uint32_t q = 1; q < r; ++q)
        if (order[q - 1]->key == up) p = q;
    if (!up.empty() && p == 0) throw std::logic_error("draft_tree: a node before its parent");
    t.parent[r] = uint8_t(p);
    t.depth[r] = uint8_t(n.key.size());
    t.cand[r] = uint8_t(n.c);
    t.id[r] = o.cand_row(n.j)[n.c];
    t.logp[r] = -n.s;
  }
  return t;
}

// the drafter's expected ids a round: 1 + the nodes' path probabilities
inline double tree_expected(const DraftTree& t) {
  double e = 1.0;
  for (uint32_t r = 1; r < t.rows; ++r) e += std::exp(t.logp[r]);
  return e;
}

// the tree's description for the list (Control::tree): rows past the tree see the anchor and themselves, at depth 1,
// outside the GDN order; the committed path cleared
inline void tree_desc(TreeDesc& d, const DraftTree& t) {
  std::vector<uint8_t> parent;
  for (uint32_t r = 0; r < 16; ++r) {
    const bool in = r < t.rows;
    d.parent[r] = r == 0 ? 0 : in ? t.parent[r] : 0;
    d.depth[r] = r == 0 ? 0 : in ? t.depth[r] : 1;
    d.anc[r] = uint16_t((r == 0 ? 0 : in ? d.anc[t.parent[r]] : 1u) | (1u << r));
    if (r > 0 && in) parent.push_back(t.parent[r]);
    d.path[r] = 0;
  }
  const std::vector<TreeStep> steps = tree_schedule(parent);
  for (uint32_t i = 0; i < 16; ++i) {
    const bool in = i < steps.size();
    d.sched[i][0] = in ? steps[i].row : 0;
    d.sched[i][1] = in && steps[i].restore >= 0 ? uint8_t(steps[i].restore) : uint8_t(TREE_NONE);
    d.sched[i][2] = in && steps[i].save >= 0 ? uint8_t(steps[i].save) : uint8_t(TREE_NONE);
    d.sched[i][3] = 0;
  }
  d.rows = t.rows;
  d.path_n = 0;
}

// a chain of `rows` rows as a tree (parent r - 1): the chain list's own rows
inline DraftTree chain_tree(uint32_t rows) {
  DraftTree t;
  t.rows = rows;
  for (uint32_t r = 1; r < rows; ++r) {
    t.parent[r] = uint8_t(r - 1);
    t.depth[r] = uint8_t(r);
  }
  return t;
}

// The greedy acceptance along the tree: from the anchor, the child whose id is the target's pick after its parent's
// row, while there is one. `out` the list's argmax a row (Engine::verify_ids). Returns the path's rows (path[0] = 0);
// its last row's pick is the next id.
inline std::vector<uint8_t> tree_accept(const DraftTree& t, const uint32_t* out) {
  std::vector<uint8_t> path{0};
  for (;;) {
    const uint32_t want = out[path.back()];
    uint32_t next = 0;
    for (uint32_t r = path.back() + 1; r < t.rows && next == 0; ++r)
      if (t.parent[r] == path.back() && t.id[r] == want) next = r;
    if (next == 0) return path;
    path.push_back(uint8_t(next));
  }
}

}  // namespace runtime
