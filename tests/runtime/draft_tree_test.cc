// runtime::draft_tree: a best-first draft tree from DSpine's pairwise table, its list description and the greedy
// acceptance along it. On random tables (2000 of them, 7 and 15 nodes, depth 15): every taken node's parent is taken
// and comes first, the walk's chain is rows 1..d, every taken node is at least as probable as every node left on the
// frontier, the ancestor masks are the parents' paths and the GDN order is runtime::tree_schedule's; a table whose
// chain dominates gives the chain list exactly; the acceptance follows the target's picks down the tree.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <print>
#include <random>
#include <set>
#include <vector>

#include "check.h"
#include "runtime/draft_tree.h"

namespace {

using runtime::dflash::DFlashDraftOut;

// a readback with random candidates (distinct ids a row) and table, and the walk's chain by its argmax
DFlashDraftOut random_out(std::mt19937& g, float spread) {
  DFlashDraftOut o{};
  o.anchor = 7;
  std::normal_distribution<float> n(0.0f, spread);
  for (uint32_t j = 0; j < 15; ++j) {
    o.pair_rms[j] = 0.5f + 0.25f * float(j % 4);   // the rows' units (draft_row_logp)
    for (uint32_t c = 0; c < 16; ++c) (j < 8 ? o.cand[j][c] : o.x_cand[j - 8][c]) = 1000 * (j + 1) + c;
    for (uint32_t s = 0; s < 16; ++s)
      for (uint32_t c = 0; c < 16; ++c) o.pair[j][s][c] = n(g);
  }
  uint32_t s = 0;
  for (uint32_t j = 0; j < 15; ++j) {
    uint32_t best = 0;
    for (uint32_t c = 1; c < 16; ++c)
      if (o.pair[j][s][c] > o.pair[j][s][best]) best = c;
    (j < 8 ? o.chosen[j] : o.x_chosen[j - 8]) = best;
    s = best;
  }
  return o;
}

void check_tree(const DFlashDraftOut& o, uint32_t nodes) {
  const runtime::DraftTree t = runtime::draft_tree(o, nodes, 15);
  CHECK_EQ(t.rows, nodes + 1);
  // the chain first: rows 1..d are the walk's picks
  uint32_t d = 0;
  while (d + 1 < t.rows && t.depth[d + 1] == d + 1 && t.parent[d + 1] == d && t.cand[d + 1] == o.chosen_at(d)) ++d;
  CHECK(d >= 1);
  for (uint32_t r = d + 1; r < t.rows; ++r) CHECK(!(t.parent[r] == d && t.cand[r] == o.chosen_at(d)));
  // parents first, depths and log-probabilities along the path
  double lp[16];
  for (uint32_t r = 1; r < t.rows; ++r) {
    CHECK(t.parent[r] < r);
    CHECK_EQ(uint32_t(t.depth[r]), uint32_t(t.depth[t.parent[r]]) + 1);
    const uint32_t j = t.depth[r] - 1;
    runtime::draft_row_logp(o, j, t.parent[r] ? t.cand[t.parent[r]] : 0, lp);
    CHECK_NEAR(t.logp[r], t.logp[t.parent[r]] + lp[t.cand[r]], 1e-12);
    CHECK_EQ(t.id[r], o.cand_row(j)[t.cand[r]]);
  }
  // best first: no node left on the frontier (a child of a taken node, or a root candidate) is more probable
  double worst = 0.0;
  for (uint32_t r = 1; r < t.rows; ++r) worst = std::min(worst, t.logp[r]);
  for (uint32_t r = 0; r < t.rows; ++r) {
    if (t.depth[r] >= 15) continue;
    std::set<uint32_t> kids;
    for (uint32_t q = 1; q < t.rows; ++q)
      if (t.parent[q] == r && t.depth[q] == t.depth[r] + 1) kids.insert(t.cand[q]);
    runtime::draft_row_logp(o, t.depth[r], r ? t.cand[r] : 0, lp);
    for (uint32_t c = 0; c < 16; ++c)
      if (!kids.contains(c)) CHECK(t.logp[r] + lp[c] <= worst + 1e-12);
  }
  // the description: ancestors, the GDN order, the rows past the tree outside it
  runtime::TreeDesc desc{};
  runtime::tree_desc(desc, t);
  CHECK_EQ(desc.rows, t.rows);
  std::vector<uint8_t> parent;
  for (uint32_t r = 1; r < t.rows; ++r) parent.push_back(t.parent[r]);
  const auto steps = runtime::tree_schedule(parent);
  for (uint32_t i = 0; i < steps.size(); ++i) CHECK_EQ(uint32_t(desc.sched[i][0]), uint32_t(steps[i].row));
  for (uint32_t r = 0; r < 16; ++r) {
    uint32_t want = 1u << r;
    if (r < t.rows)
      for (uint32_t a = r; a != 0;) want |= 1u << (a = t.parent[a]);
    else
      want |= 1u;
    CHECK_EQ(uint32_t(desc.anc[r]), want);
  }
  // the acceptance: a target that picks a random leaf's path, then an id off the tree
  std::mt19937 g(t.rows * 7919 + uint32_t(t.logp[1] * -1e6));
  const uint32_t leaf = 1 + g() % (t.rows - 1);
  std::vector<uint8_t> want{uint8_t(leaf)};
  while (want.back() != 0) want.push_back(t.parent[want.back()]);
  std::reverse(want.begin(), want.end());
  uint32_t out[16];
  for (uint32_t r = 0; r < 16; ++r) out[r] = 99;   // off the tree
  for (size_t i = 0; i + 1 < want.size(); ++i) out[want[i]] = t.id[want[i + 1]];
  CHECK(runtime::tree_accept(t, out) == want);
}

}  // namespace

int main() {
  std::mt19937 g(53);
  for (int i = 0; i < 2000; ++i) {
    const DFlashDraftOut o = random_out(g, i % 2 ? 1.0f : 4.0f);
    check_tree(o, i % 4 < 2 ? 7 : 15);
  }
  // a dominant chain: the tree is the chain list (rows 1..15 at depth r, parent r - 1, the chain's ids)
  DFlashDraftOut o = random_out(g, 0.1f);
  for (uint32_t j = 0; j < 15; ++j)
    for (uint32_t s = 0; s < 16; ++s) o.pair[j][s][o.chosen_at(j)] += 100.0f;
  const runtime::DraftTree t = runtime::draft_tree(o, 15, 15);
  runtime::TreeDesc a{}, b{};
  runtime::tree_desc(a, t);
  runtime::tree_desc(b, runtime::chain_tree(16));
  for (uint32_t r = 1; r < 16; ++r) CHECK_EQ(t.id[r], o.cand_row(r - 1)[o.chosen_at(r - 1)]);
  CHECK(std::memcmp(&a, &b, sizeof(a)) == 0);
  for (uint32_t i = 0; i < 16; ++i) CHECK(b.sched[i][0] == i && b.sched[i][1] == TREE_NONE && b.sched[i][2] == TREE_NONE);
  std::println("draft_tree_test: OK (2000 random tables at 7 and 15 nodes, a dominant chain is the chain list)");
  return 0;
}
