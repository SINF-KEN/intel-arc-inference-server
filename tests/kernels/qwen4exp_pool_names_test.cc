// The paged binaries Qwen3.8-Flash-Next's pool-form lists bind (kernels::qwen4exp::pool_variants - the names
// runtime/qwen4exp/qwen4exp_capture.cc and qwen4exp_prefill.cc form with kernels::kv_paged) against the ones
// src/kernels/CMakeLists.txt's pool block builds (passed as arguments: B70_Q4EXP_POOL_KERNELS, `kernel_<name>`), with
// the build's switches: `--kv8 0|1 --tp 0|1 --mtp 0|1 --m8 0|1`. Host only: every name bound is built, every name built
// is bound, and each is its contiguous twin's name with kernels::kv_paged's suffix. After `--set <name>` a shape set's
// (B70_Q4EXP_POOL_KERNELS_<name>; a MoE set's int8 KV forms too with --kv8 1; `--tp-set` a MoE set with its
// tensor-parallel card): its pool-form names are built by its block or Flash-Next's (a shared name), and every one its
// block lists is bound. Each list without the vision tower binds no M-RoPE build (`_MR`); with it (the set's kMropeSets
// form) the same names with the target's KV writers swapped for their `_MR` twins.
#include <cctype>
#include <cstdio>
#include <iterator>
#include <map>
#include <set>
#include <string>

#include "check.h"
#include "kernels/qwen4exp_kernels.h"

namespace {
namespace kq = kernels::qwen4exp;

// Without the tower (`off`) no name carries the M-RoPE tag; with it (`on`) the names are off's with some twins.
int check_twins(const char* what, const std::set<std::string>& off, const std::set<std::string>& on) {
  int bad = 0;
  std::set<std::string> plain;
  size_t mr = 0;
  for (const std::string& n : off)
    if (n.find("_MR_") != std::string::npos) {
      std::fprintf(stderr, "a %s pool-form list without a vision tower binds %s\n", what, n.c_str());
      ++bad;
    }
  for (const std::string& n : on) {
    const size_t at = n.find("_MR_");   // every name ends in _PG2048: a tag is followed by '_'
    mr += at != std::string::npos;
    plain.insert(at == std::string::npos ? n : n.substr(0, at) + n.substr(at + 3));
  }
  if (plain != off || mr == 0) {
    std::fprintf(stderr, "the %s pool-form lists with a vision tower are not the plain ones with %zu twins\n", what,
                 mr);
    ++bad;
  }
  return bad;
}

// `sh`'s form with the vision tower loaded (kq::kMropeSets)
const kq::Q4Shapes& with_tower(const kq::Q4Shapes& sh) {
  for (size_t i = 0; i < std::size(kq::kShapeSets); ++i)
    if (kq::kShapeSets[i] == &sh && kq::kMropeSets[i]) return *kq::kMropeSets[i];
  return sh;
}
}  // namespace

int main(int argc, char** argv) {
  std::set<std::string> built;
  std::map<std::string, std::set<std::string>> sets;
  std::set<std::string> tp_sets;
  std::string set;
  bool kv8 = false, tp = false, mtp = false, m8 = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if ((a == "--set" || a == "--tp-set") && i + 1 < argc) {
      set = argv[++i];
      sets[set];
      if (a == "--tp-set") tp_sets.insert(set);
      continue;
    }
    if (a == "--kv8" || a == "--tp" || a == "--mtp" || a == "--m8") {
      CHECK(i + 1 < argc);
      const bool on = std::string(argv[++i]) == "1";
      (a == "--kv8" ? kv8 : a == "--tp" ? tp : a == "--mtp" ? mtp : m8) = on;
      continue;
    }
    CHECK(a.rfind("kernel_", 0) == 0);
    (set.empty() ? built : sets[set]).insert(a.substr(7));
  }
  CHECK(!built.empty());
  const std::string pg = kernels::kv_paged("");
  CHECK(pg == "_PG2048");
  std::set<std::string> off, on;   // without and with the vision tower
  for (const std::string& v : kq::pool_variants(kv8, tp, mtp, m8)) {
    CHECK(v.size() > pg.size() && v.compare(v.size() - pg.size(), pg.size(), pg) == 0);
    CHECK(off.insert(v).second);   // no name twice
  }
  for (const std::string& v : kq::pool_variants(kv8, tp, mtp, m8, kq::kFlashNextMr)) CHECK(on.insert(v).second);
  if (check_twins("Qwen3.8-Flash-Next", off, on)) return 1;
  std::set<std::string> bound = off;
  bound.insert(on.begin(), on.end());
  for (const std::string& v : bound)
    if (!built.count(v)) {
      std::fprintf(stderr, "a Qwen3.8-Flash-Next pool-form list binds %s, which no CMake line builds\n", v.c_str());
      return 1;
    }
  for (const std::string& b : built)
    if (!bound.count(b)) {
      std::fprintf(stderr, "%s is in B70_Q4EXP_POOL_KERNELS but nothing binds it\n", b.c_str());
      return 1;
    }
  // the names the walks form (a few, by hand)
  CHECK(off.count("attn_prep_M1_Q24KV2_PG2048") && off.count("q4_qsa_M1_T512_W1024_I4H_PG2048") &&
        off.count("q4_qsa_attn_M1_T32_PG2048") && off.count("q4_qsa_M2048_T512_W256_PF_I4H_PG2048") &&
        off.count("pf_flash_attn_Q24KV2_PG2048") && off.count("q4_pf_sparse_attn_Q24KV2_PG2048"));
  CHECK(on.count("attn_prep_M1_Q24KV2_MR_PG2048") && on.count("q4_qsa_M1_T512_W1024_MR_I4H_PG2048") &&
        on.count("q4_qsa_M2048_T512_W256_MR_PF_I4H_PG2048"));
  CHECK(!kv8 || (off.count("q4_qsa_attn_M1_T32_KV8_PG2048") && off.count("pf_attn_prep_kv8_Q24KV2_I8S_PG2048") &&
                 off.count("q4_pf_sparse_attn_Q24KV2_KV8_I8S_PG2048") &&
                 on.count("pf_attn_prep_kv8_Q24KV2_MR_I8S_PG2048")));
  CHECK(!(mtp && m8) || (off.count("q4_qsa_M16_T512_W1024_PF_I4H_LD640_PG2048") &&
                         on.count("q4_qsa_M16_T512_W1024_MR_PF_I4H_LD640_PG2048")));
  CHECK(!mtp || (on.count("attn_prep_M2_Q24KV2_S1_PG2048") && on.count("q4_qsa_M2048_T512_W256_PF_I4H_PG2048") &&
                 on.count("pf_attn_prep_q16_Q24KV2_KVO_PG2048")));   // the MTP head keeps index positions
  CHECK(!tp || (off.count("attn_prep_M1_Q12KV1_PG2048") && off.count("pf_attn_prep_q16_Q12KV1_PG2048") &&
                on.count("attn_prep_M1_Q12KV1_MR_PG2048") && on.count("pf_attn_prep_q16_Q12KV1_MR_PG2048")));
  for (const auto& [name, own] : sets) {
    const kq::Q4Shapes* sh = nullptr;
    for (const kq::Q4Shapes* s : kq::kShapeSets)
      if (s != &kq::kFlashNext && name == s->name) sh = s;
    CHECK(sh != nullptr);
    std::set<std::string> sb, sb_on;
    const bool skv8 = kv8 && !sh->dense, stp = tp && tp_sets.count(name);
    for (const std::string& v : kq::pool_variants(skv8, stp, mtp, m8, *sh)) sb.insert(v);
    for (const std::string& v : kq::pool_variants(skv8, stp, mtp, m8, with_tower(*sh))) sb_on.insert(v);
    int bad = &with_tower(*sh) == sh ? (sb_on != sb) : check_twins(sh->name, sb, sb_on);
    sb.insert(sb_on.begin(), sb_on.end());
    for (const std::string& v : sb)
      if (!own.count(v) && !built.count(v)) {
        std::fprintf(stderr, "a %s pool-form list binds %s, which no CMake line builds\n", sh->name, v.c_str());
        ++bad;
      }
    for (const std::string& b : own)
      if (!sb.count(b)) {
        std::fprintf(stderr, "%s is in B70_Q4EXP_POOL_KERNELS_%s but nothing binds it\n", b.c_str(), sh->name);
        ++bad;
      }
    if (bad) return 1;
    std::printf("qwen4exp_pool_names_test: %s %zu paged names, %zu its own\n", sh->name, sb.size(), own.size());
  }
  std::printf("qwen4exp_pool_names_test: %zu paged binaries, bound and built\n", bound.size());
  return 0;
}
