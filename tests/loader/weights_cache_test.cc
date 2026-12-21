// --weights-cache's entries: one a checkpoint and layout, so two checkpoints of one model (its int4 and int3 expert
// exports) each keep theirs, while a new key of the same checkpoint (another engine version's repack) replaces it.
// Host only: a temporary folder holds two fake hub snapshots and the cache.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <unistd.h>
#include "check.h"
#include "loader/weights_cache.h"

namespace fs = std::filesystem;

namespace {
std::set<std::string> entries(const fs::path& dir) {
  std::set<std::string> n;
  for (const fs::directory_entry& e : fs::directory_iterator(dir)) n.insert(e.path().filename().string());
  return n;
}
// A load: a hit, or a miss that writes one piece and completes the entry.
bool load(const fs::path& dir, const fs::path& snap, const std::string& source) {
  const loader::WeightsCache c(dir.string(), "qwen4exp-tp", snap.string(), "tp halves", source);
  if (c.hit()) return true;
  loader::WeightsCache::Writer w(c, "layer-00.card-0");
  w.pod(uint32_t(7));
  w.close();
  c.finish();
  return false;
}
}  // namespace

int main() {
  char tmpl[] = "/tmp/weights_cache_test.XXXXXX";
  const fs::path root = ::mkdtemp(tmpl);
  const fs::path hub = root / "hub", dir = root / "cache";
  const fs::path int4 = hub / "models--urakozz--FN-W4A16" / "snapshots" / "abc";
  const fs::path int3 = hub / "models--urakozz--FN-int3" / "snapshots" / "def";
  const fs::path local = root / "my-export";
  for (const fs::path& p : {int4, int3, local}) {
    fs::create_directories(p);
    std::ofstream(p / "config.json") << "{}";
  }
  // an entry named without a checkpoint (the earlier naming) goes at the first miss
  fs::create_directories(dir / "qwen4exp-tp-0123456789abcdef");

  CHECK(!load(dir, int4, "repack v1"));
  CHECK(!entries(dir).contains("qwen4exp-tp-0123456789abcdef"));
  CHECK(!load(dir, int3, "repack v1"));
  CHECK_EQ(entries(dir).size(), size_t(2));   // the int3 load kept the int4 entry
  CHECK(load(dir, int4, "repack v1"));
  CHECK(load(dir, int3, "repack v1"));
  for (const std::string& n : entries(dir))
    CHECK(n.starts_with("qwen4exp-tp-urakozz--FN-W4A16-") || n.starts_with("qwen4exp-tp-urakozz--FN-int3-"));
  // another engine version's repack of the int4 checkpoint: its old entry goes, the int3 one stays
  CHECK(!load(dir, int4, "repack v2"));
  CHECK_EQ(entries(dir).size(), size_t(2));
  CHECK(load(dir, int3, "repack v1"));
  // a snapshot outside the hub cache: the folder's name
  CHECK(!load(dir, local / "", "repack v1"));
  CHECK_EQ(entries(dir).size(), size_t(3));
  bool named = false;
  for (const std::string& n : entries(dir)) named |= n.starts_with("qwen4exp-tp-my-export-");
  CHECK(named);

  fs::remove_all(root);
  std::printf("weights cache: one entry a checkpoint and layout\n");
  return 0;
}
