// on the card: Qwen3.8 one card, a verified row's bits do not depend on the list that computes it. Greedy
// speculative decoding is then lossless: its text is the plain greedy text.
//
// The engine as b70-decode and b70-serve build it for a greedy request: the int8 head, the drafter given (its packed
// int4 linears where it ships them, its 2-bit candidate head), the default KV cache, the verify lists' greedy head.
// Per prompt (code, prose, cjk; and a 4,096-id one, past every depth switch of the attention): S0 = the prompt
// prefilled, then the reference - `--steps` plain steps (verify(0) + commit(0)): their ids and each step's head input
// (the final norm's bf16 row). Then from S0 again, for every list width M the drafter reaches (2..8, and 16 for a block
// of 16: its tap list), the same ids walked M at a time - verify(M - 1) with the reference's next M - 1 ids as the
// drafts, commit(M - 1) - and every row's head input and argmax must equal the plain step's at that position, bit for
// bit. With a draft tree (tree_built()), chains of 16 through verify_tree / commit_tree likewise.
//
// `images`: the code prompt with two images in it (media_prompt.h: an 8 x 8 merged grid at 16, one image token at
// 104; random rows), the model loaded with the vision tower (the _MR builds: every list, the tree's included, at the
// media's rope shift). `kv8` / `l0-int8`: the int8 KV cache, the int8 prompt pass.
//
// usage: verify_rows_bitwise_test <target snapshot> <drafter> [--steps N (256)]
//        [--prompts code,prose,cjk,long4k,images] [kv8] [l0-int8]
// SKIP (77) when either checkpoint is missing.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "golden_common.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "loader/dflash_loader.h"
#include "loader/dflash_repack.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "media_prompt.h"
#include "runtime/control.h"
#include "runtime/dflash/dflash_drafter.h"
#include "runtime/draft_tree.h"
#include "runtime/engine.h"
#include "runtime/gemv_kind.h"

namespace {

struct Ctx {
  l0::Context& ctx;
  runtime::Engine& e;
  runtime::Control* ctl;
  l0::CmdList imm;
  size_t hidden;
  // the head input of rows [0, m): bf16 [m][hidden]
  std::vector<uint16_t> rows(uint32_t m) {
    std::vector<uint16_t> v(size_t(m) * hidden);
    imm.copy(v.data(), e.buffers().x.ptr(), v.size() * 2);
    return v;
  }
};

// A session snapshot: state (with the drafter's ring) + KV [0, pos) + the pending id.
struct Snap {
  l0::Mem st, kv;
  uint32_t pos, pending;
  explicit Snap(Ctx& c)
      : st(c.ctx, l0::MemKind::Host, c.e.state_bytes()),
        kv(c.ctx, l0::MemKind::Host, std::max(size_t(1), c.e.kv_bytes(c.e.pos()))),
        pos(c.e.pos()),
        pending(c.ctl->cur_token[0]) {
    c.e.save_state(st.ptr());
    c.e.save_kv(0, pos, kv.ptr());
  }
  void restore(Ctx& c) const {
    c.e.load_state(st.ptr(), pos);
    c.e.load_kv(0, pos, kv.ptr());
    c.ctl->cur_token[0] = pending;
    c.ctl->n_active = 1;
  }
};

struct Ref {
  std::vector<uint32_t> g;                 // g[0] = the pending id at S0, g[i + 1] = step i's argmax
  std::vector<std::vector<uint16_t>> h;    // step i's head input
};

Ref plain(Ctx& c, const Snap& s0, uint32_t steps) {
  s0.restore(c);
  Ref r;
  r.g.push_back(c.ctl->cur_token[0]);
  for (uint32_t i = 0; i < steps; ++i) {
    c.e.verify(0);
    r.h.push_back(c.rows(1));
    const uint32_t t = c.e.verify_ids()[0];
    c.e.commit(0, t);
    r.g.push_back(t);
  }
  return r;
}

// One width's walk against the reference: rows differing from the plain step (head input or argmax) and the first.
struct Walk {
  uint32_t rows = 0, bad_h = 0, bad_id = 0, first = UINT32_MAX;
};
void check_row(Walk& w, const Ref& ref, const uint16_t* h, size_t hidden, uint32_t id, uint32_t i) {
  ++w.rows;
  const bool dh = std::memcmp(h, ref.h[i].data(), hidden * 2) != 0, di = id != ref.g[i + 1];
  w.bad_h += dh;
  w.bad_id += di;
  if ((dh || di) && w.first == UINT32_MAX) w.first = i;
}

Walk walk(Ctx& c, const Snap& s0, const Ref& ref, uint32_t M) {
  s0.restore(c);
  Walk w;
  const uint32_t k = M - 1;
  for (uint32_t i = 0; i + M <= ref.h.size(); i += M) {
    uint32_t* drafts = k >= runtime::DecodeBuffers::kM ? c.ctl->wide_cur : c.ctl->cur_token;
    for (uint32_t r = 1; r <= k; ++r) drafts[r] = ref.g[i + r];
    c.e.verify(k);
    const std::vector<uint16_t> h = c.rows(M);
    for (uint32_t r = 0; r < M; ++r) check_row(w, ref, h.data() + r * c.hidden, c.hidden, c.e.verify_ids()[r], i + r);
    c.e.commit(k, ref.g[i + M]);
  }
  return w;
}

// chains of 16 through the tree list: tree_desc of a chain, the reference's ids as the drafts, commit_tree on the path
Walk tree_chain(Ctx& c, runtime::dflash::DFlashDrafter& d, const Snap& s0, const Ref& ref) {
  s0.restore(c);
  Walk w;
  constexpr uint32_t M = 16;
  std::vector<uint8_t> path(M);
  for (uint32_t r = 0; r < M; ++r) path[r] = uint8_t(r);
  for (uint32_t i = 0; i + M <= ref.h.size(); i += M) {
    d.draft(c.e, M - 1, 0.0f, 0);   // the tree list reads the drafter's saved states
    runtime::tree_desc(c.ctl->tree, runtime::chain_tree(M));
    for (uint32_t r = 1; r < M; ++r) c.ctl->wide_cur[r] = ref.g[i + r];
    c.e.verify_tree();
    const std::vector<uint16_t> h = c.rows(M);
    for (uint32_t r = 0; r < M; ++r) check_row(w, ref, h.data() + r * c.hidden, c.hidden, c.e.verify_ids()[r], i + r);
    c.e.commit_tree(path, ref.g[i + M]);
  }
  return w;
}

// diagnosis: at the first differing step s of width M, each FA layer's attention inputs and output (CaptureOptions::
// attn_dump) of the plain step at s against those of the M-row list's row at s - the first FA layer where they part.
void dump(Ctx& c, const Snap& s0, const Ref& ref, uint32_t M, uint32_t s, runtime::CaptureOptions opt) {
  const uint32_t fa = c.e.model().desc->fa_layers;
  l0::Mem dev(c.ctx, l0::MemKind::Device, size_t(fa) * runtime::kAttnDumpLayerBytes);
  const runtime::CaptureOptions base = opt;
  opt.attn_dump = dev.ptr();
  c.e.recapture_verify(opt);
  auto run = [&](uint32_t from, uint32_t k) {
    s0.restore(c);
    for (uint32_t i = 0; i < from; ++i) {
      c.e.verify(0);
      c.e.commit(0, ref.g[i + 1]);
    }
    for (uint32_t r = 1; r <= k; ++r) c.ctl->cur_token[r] = ref.g[from + r];
    c.e.verify(k);
    std::vector<uint8_t> v(dev.size());
    c.imm.copy(v.data(), dev.ptr(), v.size());
    return v;
  };
  const uint32_t g0 = s - s % M, row = s - g0;
  const std::vector<uint8_t> a = run(s, 0), b = run(g0, M - 1);
  constexpr size_t R = runtime::kAttnDumpRow;
  for (uint32_t f = 0; f < fa; ++f) {
    const uint8_t* la = a.data() + size_t(f) * runtime::kAttnDumpLayerBytes;
    const uint8_t* lb = b.data() + size_t(f) * runtime::kAttnDumpLayerBytes;
    const bool q = std::memcmp(la, lb + row * R * 4, R * 4) != 0;
    const bool g = std::memcmp(la + 8 * R * 4, lb + 8 * R * 4 + row * R * 4, R * 4) != 0;
    const bool o = std::memcmp(la + 16 * R * 4, lb + 16 * R * 4 + row * R * 2, R * 2) != 0;
    if (q || g || o) {
      std::printf("    dump M %u step %u (row %u): FA layer %u (layer %u) parts first: q %s, gate %s, out %s\n", M, s,
                  row, f, 4 * f + 3, q ? "differs" : "same", g ? "differs" : "same", o ? "differs" : "same");
      break;
    }
    if (f + 1 == fa) std::printf("    dump M %u step %u (row %u): every FA layer's q, gate and out the same\n", M, s, row);
  }
  c.e.recapture_verify(base);
}

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  std::stringstream in(s);
  for (std::string t; std::getline(in, t, ',');) v.push_back(t);
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  std::string snap, dsnap;
  try {
    snap = loader::resolve_snapshot(argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ");
    dsnap = loader::resolve_snapshot(argc > 2 ? argv[2] : "urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound");
  } catch (const std::exception& ex) {
    std::printf("SKIP: %s\n", ex.what());
    return 77;
  }
  uint32_t steps = 256;
  std::vector<std::string> prompts{"code", "prose", "cjk", "long4k"};
  runtime::CaptureOptions opt;   // diagnosis: --force-linear gemv|smallm, --force-attn v2|dpas
  bool diag = false, kv8 = false, pf_int8 = false;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--dump") diag = true;
    else if (a == "kv8") kv8 = true;
    else if (a == "l0-int8") pf_int8 = true;
    else if (i + 1 >= argc) throw std::runtime_error("option " + a + " needs a value");
    else if (a == "--steps") steps = uint32_t(std::stoul(argv[++i]));
    else if (a == "--prompts") prompts = split(argv[++i]);
    else if (a == "--force-linear") opt.force_linear = std::string(argv[++i]) == "gemv" ? runtime::LinearForce::Gemv
                                                                                       : runtime::LinearForce::SmallM;
    else if (a == "--force-attn") opt.force_attn = std::string(argv[++i]) == "v2" ? runtime::VerifyAttnForce::V2
                                                                                 : runtime::VerifyAttnForce::Dpas;
    else throw std::runtime_error("unknown option " + a);
  }
  constexpr uint32_t kMaxLen = 8192;
  l0::Context ctx(0);
  loader::LoadedModel model = loader::load(ctx, snap, kMaxLen, /*mtp=*/false, loader::LmHeadForm::Int8);
  model.mrope = std::find(prompts.begin(), prompts.end(), "images") != prompts.end();   // the vision tower's builds
  const loader::DFlashCheckpoint ck(dsnap);
  const loader::DraftFormat format = ck.packed() ? loader::DraftFormat::Int4G64 : loader::DraftFormat::Int8;
  loader::DFlashWeights w = loader::load_drafter(ctx, dsnap, model, format, 0, /*candidate_head=*/true);
  const uint32_t max_k = w.desc.max_k();
  const uint32_t head_rows = model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  runtime::dflash::DFlashDrafter d(ctx, std::move(w), head_rows, kMaxLen, max_k);
  runtime::Engine e(ctx, std::move(model), kMaxLen, /*debug_resid=*/false,
                    kv8 ? runtime::KvCache::Int8 : runtime::default_kv_cache(), &d);
  d.attach(e);
  if (pf_int8) e.set_prefill_backend(runtime::PrefillBackend::L0Int8);
  e.greedy_head(true);
  if (opt.force_linear != runtime::LinearForce::Auto || opt.force_attn != runtime::VerifyAttnForce::Auto)
    e.recapture_verify(opt);
  Ctx c{ctx, e, e.buffers().control.as<runtime::Control>(), l0::CmdList::immediate(ctx), e.model().desc->hidden};
  std::vector<uint32_t> widths;
  for (uint32_t M = 2; M <= std::min(max_k + 1, runtime::DecodeBuffers::kM); ++M) widths.push_back(M);
  if (max_k >= 15) widths.push_back(16);
  std::printf("drafter max_k %u, kv cache %s, tree list %s, %u plain steps a prompt\n", max_k,
              runtime::kv_cache_name(e.kv_cache()), e.tree_built() ? "built" : "none", steps);

  bool ok = true;
  for (const std::string& p : prompts) {
    std::vector<uint32_t> ids;
    std::shared_ptr<const runtime::PromptMedia> media;
    if (p == "images") {
      media_prompt::Prompt m = media_prompt::two_images(golden::read_ids("tests/golden/prompts/code.ids"), c.hidden);
      ids = std::move(m.ids);
      media = std::move(m.media);
    } else if (p == "long4k") {
      ids = golden::read_ids("tests/golden/prompts/long32k.ids");
      ids.resize(4096);
    } else {
      ids = golden::read_ids("tests/golden/prompts/" + p + ".ids");
    }
    e.set_media(media);   // held through the walks' restores (load_state keeps it)
    e.reset();
    e.prefill(ids);
    const Snap s0(c);
    const Ref ref = plain(c, s0, steps);
    auto report = [&](const std::string& list, const Walk& wk) {
      const bool same = wk.bad_h == 0 && wk.bad_id == 0;
      std::printf("  %-6s %-8s %3u rows: %s", p.c_str(), list.c_str(), wk.rows, same ? "bitwise the plain steps" : "");
      if (!same)
        std::printf("%u head inputs and %u ids differ, the first at step %u (position %u)", wk.bad_h, wk.bad_id,
                    wk.first, s0.pos + wk.first);
      std::printf("\n");
      ok &= same;
    };
    for (uint32_t M : widths) {
      const Walk wk = walk(c, s0, ref, M);
      report("M " + std::to_string(M), wk);
      if (diag && wk.first != UINT32_MAX && M <= runtime::DecodeBuffers::kM) dump(c, s0, ref, M, wk.first, opt);
    }
    if (e.tree_built()) report("tree 16", tree_chain(c, d, s0, ref));
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
