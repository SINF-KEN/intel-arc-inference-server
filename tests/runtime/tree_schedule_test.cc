// runtime::tree_schedule: the GDN visiting order of a draft tree, run on a symbolic state (the rows applied so far).
// Every row runs once, on its parent's path; a chain is rows 0..n with no save or restore; every tree of up to 7
// nodes (all of them) and 200,000 random trees of 15 keep at most kTreeSlots states saved (2 for 7 nodes), and a
// tree built to need them reaches 3.
#include <cstdio>
#include <print>
#include <random>
#include <vector>

#include "check.h"
#include "runtime/tree_schedule.h"

namespace {

// runs the schedule; returns the most slots held at once, or -1 when a row ran on another state than its path or a
// restore read a slot never saved
int run(const std::vector<uint8_t>& parent) {
  const auto steps = runtime::tree_schedule(parent);
  const size_t rows = parent.size() + 1;
  if (steps.size() != rows || steps[0].row != 0 || steps[0].restore != -1) return -1;
  std::vector<std::vector<uint8_t>> slot(runtime::kTreeSlots);
  std::vector<bool> held(runtime::kTreeSlots, false), seen(rows, false);
  std::vector<uint8_t> cur;
  int most = 0;
  for (const auto& s : steps) {
    if (seen[s.row]) return -1;
    seen[s.row] = true;
    if (s.restore >= 0) {   // the restored state must be the parent's path (checked below)
      if (!held[s.restore]) return -1;
      cur = slot[s.restore];
    }
    std::vector<uint8_t> path;   // the row's ancestors, the anchor first
    for (uint32_t r = s.row; r;) path.insert(path.begin(), r = parent[r - 1]);
    if (s.row && cur != path) return -1;
    cur.push_back(s.row);
    if (s.save >= 0) {   // the lowest free slot is taken, so the highest saved is the most held at once
      slot[s.save] = cur;
      held[s.save] = true;
      most = std::max(most, s.save + 1);
    }
  }
  return most;
}

}  // namespace

int main() {
  // a chain: rows in order, nothing saved
  for (uint32_t n : {1u, 7u, 15u}) {
    std::vector<uint8_t> chain(n);
    for (uint32_t r = 1; r <= n; ++r) chain[r - 1] = uint8_t(r - 1);
    const auto steps = runtime::tree_schedule(chain);
    for (uint32_t r = 0; r <= n; ++r) CHECK(steps[r].row == r && steps[r].restore == -1 && steps[r].save == -1);
    CHECK_EQ(run(chain), 0);
  }
  // every tree of up to 7 nodes (parent[r - 1] any of 0..r - 1)
  int most7 = 0;
  for (uint32_t n = 1; n <= 7; ++n) {
    std::vector<uint8_t> p(n, 0);
    for (;;) {
      const int m = run(p);
      CHECK(m >= 0);
      most7 = std::max(most7, m);
      uint32_t i = 0;
      while (i < n && ++p[i] > i) p[i++] = 0;
      if (i == n) break;
    }
  }
  CHECK_EQ(most7, 2);
  // random trees of 15, both uniform parents and the best-first shape (a parent among the last few rows)
  std::mt19937 rng(7);
  int most15 = 0;
  for (uint32_t t = 0; t < 200000; ++t) {
    std::vector<uint8_t> p(15);
    for (uint32_t r = 1; r <= 15; ++r)
      p[r - 1] = uint8_t(t % 2 ? rng() % r : r - 1 - rng() % std::min<uint32_t>(r, 3));
    const int m = run(p);
    CHECK(m >= 0);
    most15 = std::max(most15, m);
  }
  CHECK(most15 <= int(runtime::kTreeSlots));
  // three nested light subtrees: the anchor with two subtrees of 7, each with two of 3, each with two of 1
  const std::vector<uint8_t> full = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7};
  CHECK_EQ(run(full), 3);
  std::print("tree_schedule: chains in order, every tree of <= 7 nodes within 2 saved states, 200000 trees of 15 "
             "within {} (most {}), a full binary tree at 3\n", runtime::kTreeSlots, most15);
  return 0;
}
