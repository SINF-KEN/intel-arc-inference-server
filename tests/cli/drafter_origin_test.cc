// cli::drafter_origin: the release a drafter was made from (its dflash_recipe.json's `source` and `made`, or a release's
// own HF cache path) and the one line that names a newer drafter for an outdated one (kOutdated).
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "check.h"
#include "cli/drafter_origin.h"

namespace fs = std::filesystem;
namespace o = cli::drafter_origin;

int main() {
  const std::string q4 = "Qwen4-35B-A3B";
  const std::string newer =
      "drafter: an older export (made from RadixArk's drafter); the long-context one: hf download "
      "urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound";

  // the source's three spellings: an HF cache path, the same with the cache root cut, a repo id at a revision
  CHECK_EQ(o::repo_of("/home/u/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21"),
           std::string("RadixArk/Qwen4-35B-A3B-Dflash2"));
  CHECK_EQ(o::repo_of("<hf cache>/models--incoai--Qwen3.8-Flash-Next-DFlash2/snapshots/a22a1744"),
           std::string("incoai/Qwen3.8-Flash-Next-DFlash2"));
  CHECK_EQ(o::repo_of("z-lab/Qwen3.8-27B-DFlash2@50307d4c"), std::string("z-lab/Qwen3.8-27B-DFlash2"));

  // our export made from RadixArk's release: its source and day on the line, and the newer drafter named
  const o::Origin radix = o::from(
      R"({"source": "/home/u/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21",
          "made": "2026-12-06T21:35Z"})",
      "/c/models--urakozz--Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound/snapshots/1/");
  CHECK_EQ(o::describe(radix), std::string(", made from RadixArk/Qwen4-35B-A3B-Dflash2 on 2026-12-06"));
  CHECK_EQ(o::warning(q4, radix), newer);
  CHECK_EQ(o::warning("Qwen3.8-Flash-Next", radix), std::string());   // the table is per model

  // the export made from incoai's: no warning
  const o::Origin incoai =
      o::from(R"({"source": "incoai/Qwen4-35B-A3B-DFlash2@c5a91526", "made": "2026-12-12T22:25Z"})", "/c/x/");
  CHECK_EQ(o::describe(incoai), std::string(", made from incoai/Qwen4-35B-A3B-DFlash2 on 2026-12-12"));
  CHECK_EQ(o::warning(q4, incoai), std::string());

  // a recipe without `source`: nothing on the line, no warning
  const o::Origin none = o::from(R"({"made": "2026-12-06T21:35Z"})", "/c/models--RadixArk--Qwen4-35B-A3B-Dflash2/s/");
  CHECK_EQ(o::describe(none), std::string());
  CHECK_EQ(o::warning(q4, none), std::string());

  // RadixArk's bf16 release loaded as it is (no recipe): known by its snapshot path, warned, no day on the line
  const o::Origin release = o::from("", "/c/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21/");
  CHECK_EQ(release.source, std::string("RadixArk/Qwen4-35B-A3B-Dflash2"));
  CHECK_EQ(o::describe(release), std::string());
  CHECK_EQ(o::warning(q4, release), newer);
  CHECK_EQ(o::warning(q4, o::from("", "/local/drafter/")), std::string());   // a folder outside the cache

  // read: a snapshot directory's recipe from the disk
  const fs::path dir = fs::temp_directory_path() / "drafter_origin_test";
  fs::create_directories(dir);
  std::ofstream(dir / "config.json") << "{}";
  std::ofstream(dir / "dflash_recipe.json")
      << R"({"source": "/h/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d", "made": "2026-12-06T21:35Z"})";
  CHECK_EQ(o::warning(q4, o::read(dir.string())), newer);
  fs::remove_all(dir);
  std::puts("drafter_origin_test OK");
  return 0;
}
