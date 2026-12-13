// A draft tree in the 16-row tap list against the chain list, on the card with the target and the DSpine export.
//   chain  a chain-shaped tree (parent r - 1) through Engine::verify_tree / commit_tree: the 16 argmax ids, the taps, and
//          after the commit of the accepted rows the state (GDN state flushed, conv ring, drafter ring), the KV cache
//          and the next draft, byte for byte the chain list's (Engine::verify(15) / commit)
//   path   a best-first tree of 15 nodes; for its deepest node off the walk's chain, the path committed through the tree
//          and the same ids committed through the chain list: the path rows' ids and taps, and after the commit the
//          state (the conv ring past the commit aside: the lists' rejected rows), the KV and the next draft, byte for
//          byte (a row's attention walks its path's keys as the chain list's row of the same depth does)
// Args: <target> <DSpine export> [prompt rows]. SKIP 77 without either.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "golden_common.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "loader/dflash_loader.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "runtime/dflash/dflash_drafter.h"
#include "runtime/buffer_sizes.h"
#include "runtime/draft_tree.h"
#include "runtime/engine.h"

namespace {

constexpr uint32_t kMaxLen = 16384, kK = 15;

struct Snap {
  std::vector<uint8_t> state, kv;
  uint32_t pos = 0;
};
Snap snap(runtime::Engine& e) {
  Snap s;
  s.pos = e.pos();
  s.state.resize(e.state_bytes());
  e.save_state(s.state.data());
  s.kv.resize(e.kv_bytes(s.pos));
  e.save_kv(0, s.pos, s.kv.data());
  return s;
}
void restore(runtime::Engine& e, const Snap& s, uint32_t pending) {
  e.load_state(s.state.data(), s.pos);
  e.load_kv(0, s.pos, s.kv.data());
  e.control()->cur_token[0] = pending;
}
// The conv ring's slots of positions pos .. pos + 15 zeroed: the rows a list wrote past the commit (another tree's
// rejected rows there), which the next verify overwrites before any conv reads them.
void blank_ring_past(Snap& s, const model::ModelDesc& desc) {
  const runtime::PersistentSizes p = runtime::PersistentDims::sizes(0, desc);
  const size_t slot = size_t(desc.gdn_conv_dim()) * 2, ring = runtime::PersistentDims::kConvRing;
  for (uint32_t l = 0; l < desc.gdn_layers; ++l)
    for (uint32_t i = 0; i < 16; ++i)
      std::memset(&s.state[p.gdn_state + (l * ring + (s.pos + i) % ring) * slot], 0, slot);
}
size_t diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  if (a.size() != b.size()) return SIZE_MAX;
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
  return n;
}
std::vector<uint8_t> taps(l0::CmdList& imm, runtime::dflash::DFlashDrafter& d) {
  std::vector<uint8_t> t(d.taps().size());
  imm.copy(t.data(), d.taps().ptr(), t.size());
  return t;
}
std::vector<uint32_t> next_draft(runtime::Engine& e, runtime::dflash::DFlashDrafter& d) {
  const runtime::dflash::DFlashDraftOut& o = d.draft(e, kK, 0.0f, 0);
  std::vector<uint32_t> v;
  for (uint32_t j = 0; j < kK; ++j) v.push_back(o.id(j));
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  std::string snap_t, snap_d;
  try {
    snap_t = loader::resolve_snapshot(argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ");
    if (argc < 3) throw std::runtime_error("no DSpine export given");
    snap_d = loader::resolve_snapshot(argv[2]);
  } catch (const std::exception& ex) {
    std::printf("SKIP: %s\n", ex.what());
    return 77;
  }
  const uint32_t n = argc > 3 ? uint32_t(std::stoul(argv[3])) : 2062;
  std::vector<uint32_t> ids = golden::read_ids("tests/golden/prompts/long32k.ids");
  ids.resize(n);
  l0::Context ctx(0);
  loader::LoadedModel model = loader::load(ctx, snap_t, kMaxLen, /*mtp=*/false, loader::LmHeadForm::Int8);
  // the 2-bit candidate head DSpine's draft list runs over (b70-decode's --spec dflash)
  loader::DFlashWeights w = loader::load_drafter(ctx, snap_d, model, loader::DraftFormat::Int4G64, 0, /*candidate_head=*/true);
  const uint32_t head_rows = model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  runtime::dflash::DFlashDrafter d(ctx, std::move(w), head_rows, kMaxLen, kK);
  runtime::Engine e(ctx, std::move(model), kMaxLen, /*debug_resid=*/false, runtime::KvCache::Bf16, &d);
  d.attach(e);
  e.greedy_head(true);
  CHECK(e.tree_built());
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  e.prefill(ids);
  const uint32_t pending = e.control()->cur_token[0];
  const Snap s0 = snap(e);
  bool ok = true;

  // --- chain: a chain-shaped tree is the chain list ---------------------------------------------------------------
  {
    const runtime::dflash::DFlashDraftOut& o = d.draft(e, kK, 0.0f, 0);
    std::vector<uint32_t> drafts;
    for (uint32_t j = 0; j < kK; ++j) drafts.push_back(o.id(j));
    e.verify(kK);
    const std::vector<uint32_t> out_a(e.verify_ids(), e.verify_ids() + 16);
    const std::vector<uint8_t> taps_a = taps(imm, d);
    uint32_t j = 0;
    while (j < kK && drafts[j] == out_a[j]) ++j;
    e.commit(j, out_a[j]);
    const Snap a = snap(e);
    const std::vector<uint32_t> next_a = next_draft(e, d);

    restore(e, s0, pending);
    d.draft(e, kK, 0.0f, 0);
    runtime::tree_desc(e.control()->tree, runtime::chain_tree(16));
    for (uint32_t r = 1; r < 16; ++r) e.control()->wide_cur[r] = drafts[r - 1];
    e.verify_tree();
    const std::vector<uint32_t> out_b(e.verify_ids(), e.verify_ids() + 16);
    const std::vector<uint8_t> taps_b = taps(imm, d);
    std::vector<uint8_t> path;
    for (uint32_t r = 0; r <= j; ++r) path.push_back(uint8_t(r));
    e.commit_tree(path, out_b[j]);
    const Snap b = snap(e);
    const std::vector<uint32_t> next_b = next_draft(e, d);
    const bool c_ok = out_a == out_b && taps_a == taps_b && a.pos == b.pos && diff(a.state, b.state) == 0 &&
                      diff(a.kv, b.kv) == 0 && next_a == next_b;
    std::printf("chain: %u accepted, ids %s, taps %s, state %zu B differ, KV %zu B differ, next draft %s: %s\n", j,
                out_a == out_b ? "equal" : "DIFFER", taps_a == taps_b ? "equal" : "DIFFER", diff(a.state, b.state),
                diff(a.kv, b.kv), next_a == next_b ? "equal" : "DIFFERS", c_ok ? "ok" : "WRONG");
    ok &= c_ok;
  }

  // --- path: a tree's off-chain path against the same ids through the chain list --------------------------------
  {
    restore(e, s0, pending);
    const runtime::dflash::DFlashDraftOut& o = d.draft(e, kK, 0.0f, 0);
    const runtime::DraftTree t = runtime::draft_tree(o, kK, kK);
    uint32_t leaf = 0;   // the deepest row past the chain's
    for (uint32_t r = 1; r < t.rows; ++r)
      if (t.parent[r] != r - 1 || t.depth[r] != r)
        if (leaf == 0 || t.depth[r] > t.depth[leaf]) leaf = r;
    CHECK(leaf != 0);
    std::vector<uint8_t> path{uint8_t(leaf)};
    while (path.back() != 0) path.push_back(t.parent[path.back()]);
    std::reverse(path.begin(), path.end());
    const uint32_t j = uint32_t(path.size()) - 1;
    runtime::tree_desc(e.control()->tree, t);
    for (uint32_t r = 1; r < 16; ++r) e.control()->wide_cur[r] = r < t.rows ? t.id[r] : pending;
    e.verify_tree();
    const std::vector<uint8_t> taps_t = taps(imm, d);
    std::vector<uint32_t> out_t;
    for (uint8_t r : path) out_t.push_back(e.verify_ids()[r]);
    const uint32_t next = out_t.back();
    e.commit_tree(path, next);
    Snap a = snap(e);
    blank_ring_past(a, *e.model().desc);
    const std::vector<uint32_t> next_a = next_draft(e, d);

    restore(e, s0, pending);
    d.draft(e, kK, 0.0f, 0);
    for (uint32_t r = 1; r < 16; ++r) e.control()->wide_cur[r] = r <= j ? t.id[path[r]] : pending;
    e.verify(kK);
    std::vector<uint32_t> out_c(e.verify_ids(), e.verify_ids() + j + 1);
    const std::vector<uint8_t> taps_c = taps(imm, d);
    const size_t tap_row = taps_c.size() / 16;   // [16 rows][5 taps][hidden] bf16
    bool taps_eq = true;
    for (uint32_t t = 0; t <= j; ++t)
      taps_eq &= std::memcmp(&taps_t[path[t] * tap_row], &taps_c[t * tap_row], tap_row) == 0;
    e.commit(j, next);
    Snap b = snap(e);
    blank_ring_past(b, *e.model().desc);
    const std::vector<uint32_t> next_b = next_draft(e, d);
    const bool p_ok = out_t == out_c && taps_eq && a.pos == b.pos && diff(a.state, b.state) == 0 &&
                      diff(a.kv, b.kv) == 0 && next_a == next_b;
    std::printf("path: row %u at depth %u (%u rows in the tree), path ids %s, taps %s, state %zu B differ, KV %zu B "
                "differ, next draft %s: %s\n",
                leaf, j, t.rows, out_t == out_c ? "equal" : "DIFFER", taps_eq ? "equal" : "DIFFER",
                diff(a.state, b.state), diff(a.kv, b.kv),
                next_a == next_b ? "equal" : "DIFFERS", p_ok ? "ok" : "WRONG");
    ok &= p_ok;
  }
  std::printf("tree_verify_test: %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}
