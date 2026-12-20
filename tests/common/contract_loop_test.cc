// Host only: GCC 16.2 drops a contract_assert that is an index for, while or do loop's whole body (braced or not,
// at -O0 too; a range-for's is kept), so the tree folds such a check into one contract_assert after the loop
// (std::all_of or a flag) and tests/common/contract_loop_lint.py keeps the pattern out. This test holds both: the
// folded form dies on a bad element, and the lone form is what the compiler is known to do - on GCC 16.2 it is
// dropped (the test fails once the compiler keeps it); on any other compiler it must die (fails if the drop comes back).
// TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "check.h"
#include "contract_death.h"

namespace {

[[gnu::noinline]] void lone(const std::vector<int>& v) {
  for (size_t i = 0; i < v.size(); ++i) contract_assert(v[i] >= 0);   // contract-loop-lint: kept (the pattern itself)
}

[[gnu::noinline]] void folded(const std::vector<int>& v) {
  contract_assert(std::ranges::all_of(v, [](int x) { return x >= 0; }));
}

}  // namespace

int main() {
  const std::vector<int> bad{1, -1, 2}, good{1, 2};
  CHECK(dies([&] { folded(bad); }));
  CHECK(!dies([&] { folded(good); }));
  CHECK(!dies([&] { lone(good); }));
  const bool lone_checks = dies([&] { lone(bad); });
#if __GNUC__ == 16 && __GNUC_MINOR__ == 2
  if (lone_checks) {
    std::fprintf(stderr, "contract_loop_test: GCC 16.2 now keeps a contract_assert that is a loop's whole body - "
                         "the std::all_of folds may go back to loops; update this test\n");
    return 1;
  }
  std::printf("contract_loop_test: OK (GCC 16.2 still drops the lone loop assert; the all_of form dies)\n");
#else
  CHECK(lone_checks);
  std::printf("contract_loop_test: OK (the lone loop assert and the all_of form both die)\n");
#endif
  return 0;
}
