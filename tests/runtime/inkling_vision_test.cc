// inkling_vision_test - Inkling 2 Mini's vision tower on the card (runtime::vision::InklingTower) against transformers'
// Inkling2VisionModel, which tools/oracle/inkling2_vision_ref.py ran on the CPU in bf16 (as served) and in fp32:
//
//   inkling_vision_test <snapshot dir | repo id> <oracle dir> [case ...]
//
// <oracle dir> holds one directory a case (patches.bf16, the bf16 run's last.bf16 / out.bf16, the fp32 run's last.f32 /
// out.f32, case.json). Every case is encoded twice on one tower built for the largest of them.
//
//   1. bytes: the tower's two allocations are weight_bytes + scratch_bytes
//   2. refusals: an image over max_patches and a grid of more than one frame throw
//   3. the features: the projected features [tokens][2304] and the final block output [1 + patches][1024] (the class
//      token's row first), held to the oracle by the gap bf16 itself has to the fp32 run. With e = 1 - mean row cosine
//      of the bf16 oracle to the fp32 run (its own rounding noise; tools/probe/inkling_vision_pocl.py `tower` ran this
//      plan on the CPU with fp32 sums standing in for pf_gemm, and prints it next to ours):
//        1 - mean cos(ours, fp32)  <= 1.5 e + 1e-4   (no worse than the bf16 run, with margin)
//        1 - mean cos(ours, bf16)  <= 3 e + 1e-4     (the oracle's noise e, ours, and margin)
//        max |ours - fp32|         <= 3 max |bf16 - fp32| + 1e-3
//        1 - min cos(ours, fp32)   <= 2 (1 - min cos(bf16, fp32)) + 1e-3
//      A wrong layout, a missing term or a wrong kernel moves the cosines far more than bf16 noise does. On the five
//      cases ours is at most 1.43 e from the fp32 run on average (the small grid's hidden rows) and its worst row at
//      most 1.9 times as far as the oracle's (the mid grid's hidden rows: 0.965 against 0.981); one wrong row is a
//      cosine near 0.
//   4. determinism: the second encode is bitwise the first
//
// Prints the encode time of each case (the first call includes the kernels' first launch). Exit 77 (SKIP) without a
// card, a snapshot with Inkling's model.visual.* or the oracle directory.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "l0/context.h"
#include "loader/snapshot.h"
#include "runtime/vision/inkling_tower.h"

namespace {
namespace fs = std::filesystem;
namespace rv = runtime::vision;

template <class T>
std::vector<T> read_raw(const fs::path& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  CHECK(f.good());
  std::vector<T> v(size_t(f.tellg()) / sizeof(T));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
  return v;
}
std::vector<float> widen(const std::vector<uint16_t>& v) {
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); ++i) f[i] = common::bf16_to_f32(v[i]);
  return f;
}

struct Gap {
  double mean_cos = 0, min_cos = 1, max_abs = 0;
};
Gap gap(const std::vector<float>& a, const std::vector<float>& b, size_t rows, size_t cols) {
  CHECK_EQ(a.size(), rows * cols);
  CHECK_EQ(b.size(), rows * cols);
  Gap g;
  for (size_t r = 0; r < rows; ++r) {
    double dot = 0, na = 0, nb = 0;
    for (size_t c = 0; c < cols; ++c) {
      const double x = a[r * cols + c], y = b[r * cols + c];
      dot += x * y;
      na += x * x;
      nb += y * y;
      g.max_abs = std::max(g.max_abs, std::fabs(x - y));
    }
    const double cos = na > 0 && nb > 0 ? dot / std::sqrt(na * nb) : (na == nb ? 1.0 : 0.0);
    g.mean_cos += cos;
    g.min_cos = std::min(g.min_cos, cos);
  }
  g.mean_cos /= double(rows);
  return g;
}

// ours (bf16 words) against the bf16 and fp32 oracles at `rows` x `cols`; false when over the bars in the header
bool judge(const char* what, const std::string& name, const std::vector<uint16_t>& ours,
           const std::vector<uint16_t>& bf, const std::vector<float>& f32, size_t rows, size_t cols) {
  const std::vector<float> g = widen(ours), b = widen(bf);
  const Gap bf_f = gap(b, f32, rows, cols), ours_f = gap(g, f32, rows, cols), ours_b = gap(g, b, rows, cols);
  const double e = 1.0 - bf_f.mean_cos;
  const bool ok = 1.0 - ours_f.mean_cos <= 1.5 * e + 1e-4 && 1.0 - ours_b.mean_cos <= 3 * e + 1e-4 &&
                  ours_f.max_abs <= 3 * bf_f.max_abs + 1e-3 && 1.0 - ours_f.min_cos <= 2 * (1.0 - bf_f.min_cos) + 1e-3;
  std::printf("  %-8s %-7s bf16 oracle vs fp32: cos mean %.6f min %.6f max|d| %.4g | ours vs fp32: cos mean %.6f "
              "min %.6f max|d| %.4g | ours vs bf16: cos mean %.6f min %.6f max|d| %.4g  %s\n",
              what, name.c_str(), bf_f.mean_cos, bf_f.min_cos, bf_f.max_abs, ours_f.mean_cos, ours_f.min_cos,
              ours_f.max_abs, ours_b.mean_cos, ours_b.min_cos, ours_b.max_abs, ok ? "ok" : "**OUTSIDE THE BARS**");
  return ok;
}

// the grid is in image tokens: [1, rows, cols]; the tower's patches are 4 a token
struct Case {
  std::string name;
  uint32_t t = 0, h = 0, w = 0;
  fs::path dir;
  uint32_t tokens() const { return t * h * w; }
  uint32_t patches() const { return 4 * tokens(); }
};

// case.json is {"name": ..., "grid": [1, rows, cols], ...}: the grid is all this test needs from it
Case load_case(const fs::path& dir) {
  Case c;
  c.name = dir.filename().string();
  c.dir = dir;
  const common::json::Value j = loader::read_json((dir / "case.json").string());
  const auto& grid = j.at("grid").arr();
  CHECK_EQ(grid.size(), size_t(3));
  c.t = uint32_t(grid[0].num());
  c.h = uint32_t(grid[1].num());
  c.w = uint32_t(grid[2].num());
  return c;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <snapshot dir | repo id> <oracle dir> [case ...]\n", argv[0]);
    return 2;
  }
  std::string snap;
  try {
    snap = loader::resolve_snapshot(argv[1]);
  } catch (const std::exception& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  if (!rv::has_inkling_vision(snap)) {
    std::printf("SKIP: %s holds no Inkling model.visual.* (Inkling 2 Mini's checkpoint does)\n", snap.c_str());
    return 77;
  }
  const fs::path root = argv[2];
  std::vector<Case> cases;
  if (argc > 3) {
    for (int i = 3; i < argc; ++i) cases.push_back(load_case(root / argv[i]));
  } else if (fs::is_directory(root)) {
    std::vector<fs::path> dirs;
    for (const auto& e : fs::directory_iterator(root))
      if (fs::exists(e.path() / "case.json")) dirs.push_back(e.path());
    std::sort(dirs.begin(), dirs.end());
    for (const auto& d : dirs) cases.push_back(load_case(d));
  }
  if (cases.empty()) {
    std::printf("SKIP: no oracle cases under %s (tools/oracle/inkling2_vision_ref.py writes them)\n", root.c_str());
    return 77;
  }
  // the card last: a box without the snapshot or the oracle skips on those
  uint32_t gpus = 0;
  try {
    gpus = l0::Context::gpu_count();
  } catch (const std::exception&) {   // no Level Zero driver at all
  }
  if (gpus == 0) {
    std::printf("SKIP: no Level Zero GPU\n");
    return 77;
  }

  const rv::InklingDesc d = rv::inkling_vision_desc(snap);
  uint32_t max_patches = 0;
  for (const Case& c : cases) max_patches = std::max(max_patches, c.patches());
  l0::Context ctx(0);
  std::printf("vision tower: weights %zu B, scratch %zu B for %u patches\n", rv::weight_bytes(d),
              rv::scratch_bytes(d, max_patches), max_patches);
  rv::InklingTower tower(ctx, snap, d, max_patches);
  CHECK_EQ(tower.device_bytes(), rv::weight_bytes(d) + rv::scratch_bytes(d, max_patches));

  std::vector<uint16_t> sink(size_t(max_patches) / 4 * d.text_hidden);
  const std::vector<uint16_t> none(size_t(8) * d.patch_dim());
  bool refused = false;
  try {
    tower.encode(none.data(), 2, 1, 2, sink.data());
  } catch (const std::exception&) {
    refused = true;
  }
  CHECK(refused);   // more than one frame
  refused = false;
  try {
    tower.encode(none.data(), 1, 1, max_patches, sink.data());
  } catch (const std::exception&) {
    refused = true;
  }
  CHECK(refused);   // more tokens than the tower was built for

  bool ok = true;
  for (const Case& c : cases) {
    const uint32_t n = c.patches(), tokens = c.tokens();
    std::printf("%s: grid %u x %u tokens = %u tokens, %u patches\n", c.name.c_str(), c.h, c.w, tokens, n);
    const std::vector<uint16_t> patches = read_raw<uint16_t>(c.dir / "patches.bf16");
    CHECK_EQ(patches.size(), size_t(n) * d.patch_dim());
    std::vector<uint16_t> out(size_t(tokens) * d.text_hidden), again(out.size()), hidden(size_t(n + 1) * d.hidden);
    tower.encode(patches.data(), c.t, c.h, c.w, out.data());
    const double first_ms = tower.last_ms();
    tower.read_hidden(hidden.data(), n + 1);
    tower.encode(patches.data(), c.t, c.h, c.w, again.data());
    std::printf("  encode %.1f ms first, %.1f ms second\n", first_ms, tower.last_ms());
    ok &= judge("hidden", c.name, hidden, read_raw<uint16_t>(c.dir / "last.bf16"), read_raw<float>(c.dir / "last.f32"),
                n + 1, d.hidden);
    ok &= judge("features", c.name, out, read_raw<uint16_t>(c.dir / "out.bf16"), read_raw<float>(c.dir / "out.f32"),
                tokens, d.text_hidden);
    const bool same = std::memcmp(out.data(), again.data(), out.size() * 2) == 0;
    std::printf("  second encode bitwise the first: %s\n", same ? "yes" : "**NO**");
    ok &= same;
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
