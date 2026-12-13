#pragma once
// The GDN layers' visiting order for a draft tree verified in one list. Row 0 is the anchor (the pending id), rows
// 1..n the tree's nodes in best-first order, parent[r] < r (the anchor 0 for the first row's nodes). The recurrence
// runs the rows depth-first from the anchor: a row's state is its parent's state after the parent's row, so the state
// is carried down one branch and, where a row has several children, saved after it: the first child continues on
// the carried state, each later child restores it. Children go lightest subtree first, the heaviest last, whose
// restore frees the slot - so a slot is held only below light children. A light child's subtree holds at most half of what is left below its parent
// (16 rows -> 7 -> 3 -> 1), so a tree of 15 nodes keeps at most 3 states saved at once and a tree of 7 at most 2:
// the scratch the GDN step holds per head (kSlots). Ties between equal subtrees go to the lower row first, so the
// order is a function of the parents alone; a chain's order is rows 0..n with no save or restore (the chain build's).
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace runtime {

struct TreeStep {
  uint8_t row;       // the row the step runs (its pending row and conv tap at this list index)
  int8_t restore;    // >= 0: load the state saved in this slot before the row (the parent's), -1 none
  int8_t save;       // >= 0: save the state after the row in this slot (the row has later children), -1 none
};

inline constexpr uint32_t kTreeSlots = 3;   // saved states at once, a tree of up to 15 nodes

// parent[r - 1] for rows r = 1..n (each < r). Returns n + 1 steps, the anchor's first.
inline std::vector<TreeStep> tree_schedule(const std::vector<uint8_t>& parent) {
  const uint32_t rows = uint32_t(parent.size()) + 1;
  if (rows > 16) throw std::invalid_argument("tree_schedule: at most 15 nodes");
  std::vector<std::vector<uint8_t>> kids(rows);
  for (uint32_t r = 1; r < rows; ++r) {
    if (parent[r - 1] >= r) throw std::invalid_argument("tree_schedule: a row's parent comes before it");
    kids[parent[r - 1]].push_back(uint8_t(r));
  }
  std::vector<uint32_t> size(rows, 1);
  for (uint32_t r = rows; r-- > 1;) size[parent[r - 1]] += size[r];
  for (auto& k : kids)   // lightest first, the heaviest last; equal sizes the lower row first
    std::stable_sort(k.begin(), k.end(), [&](uint8_t a, uint8_t b) { return size[a] < size[b]; });
  std::vector<TreeStep> out;
  bool used[kTreeSlots + 1] = {};
  // (row, the slot holding its parent's state to restore first, or -1)
  std::vector<std::pair<uint8_t, int8_t>> todo{{0, -1}};
  std::vector<int8_t> last_child_of(rows, -1);   // a saved row's slot frees at its last child's restore
  while (!todo.empty()) {
    const auto [r, restore] = todo.back();
    todo.pop_back();
    if (restore >= 0 && last_child_of[r] >= 0) used[restore] = false;
    TreeStep s{r, restore, -1};
    if (kids[r].size() > 1) {
      int8_t slot = 0;
      while (used[slot]) ++slot;
      if (slot >= int8_t(kTreeSlots)) throw std::logic_error("tree_schedule: more than kTreeSlots states saved");
      used[slot] = true;
      s.save = slot;
      // the stack pops the lightest first: it continues on the carried state, every later child restores r's,
      // and the heaviest's restore frees the slot
      last_child_of[kids[r].back()] = slot;
      for (size_t i = kids[r].size(); i-- > 0;) todo.push_back({kids[r][i], i ? slot : int8_t(-1)});
    } else if (kids[r].size() == 1) {
      todo.push_back({kids[r][0], -1});
    }
    out.push_back(s);
  }
  return out;
}

}  // namespace runtime
