// Qwen3.8-Flash-Next's MoE prompt-pass glue against the forms it replaced, on the
// card with synthetic data (no checkpoint):
//   1. route    the prefill's q4_route (_P768, ROUTE_SG: one sub-group a token) against decode's binary (the 256-lane
//               form) on the same logits - every word of every route row (ids, order, weights, the shared gate, the
//               two diagnostics) at C 2048 and 37; the rows: random, four-level logits (128-way ties), all equal,
//               fifteen equal maxima across lanes and registers (the rank-9 / rank-10 boundary inside a tie), three
//               live experts (the other slots p = 0 ties); the pad columns past the router's 528 are NaN.
//               `--glue-against <dir>`: the _P route of another kernel dir against this build's at C 2048 / 4096 /
//               8192, q4m's and Flash-Next's shapes, byte-equal plus this build's _P against its decode binary, the
//               arms timed interleaved (A B A B ..., medians of 15 pairs; --same 1: the identical-binary row)
//   2. gather   q4_pf_gather_routed + the _SHX gate||up (the shared expert's rows from x) against q4_pf_gather + the
//               plain binary, after pf_moe_sort_mw over the routes of 1: every routed row of xg (the shared rows of
//               the new xg stay poisoned) and every row of h up to the shared expert's last token - one card's 2560 x
//               1280 and a tp card's 2560 x 640, direct and _TBL (ids divisible by 5 in pinned host memory)
//   3. combine  q4_pf_moe_combine (16-byte pieces) and q4_pf_moe_combine_tp (a tp card's) against the one-column
//               builds (_C1): every output word
//   4. plan     the direct expert GEMMs (part 2's _SHX gate||up, one card's bf16 down 640 x 2560 and a tp
//               card's down 320 x 2560; the _TBL ones keep the old plan) on the spill-free register plan against
//               their _DB twins (the register double buffer they replaced) on the same inputs: every output word
// The builds' spill sizes are printed (spill 0 required of the new route, gather and combines and of the four direct
// expert GEMMs; the plain gate||up, the _TBL ones and the _DB twins spill). `--time` adds each kernel's
// time old against new at C 2048 (interleaved pairs after a warm-up round). `--q4m` alone: the one-card expert GEMMs
// at 4096 rows, Qwen4-35B-A3B's and Flash-Next's, against their _CVT0 builds (q4m below). `--tp-aix` alone:
// Qwen4-35B-A3B's tp card gate||up, the _AIX binary against the gather + _SHX at 2048, 4096 and 8192 rows (tp_aix below).
// Needs a B70; exit 77 (SKIP) without a GPU.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "pf_moe_ref.h"
#include "runtime/prefill/int8_signs.h"

namespace {
namespace qk = kernels::qwen4exp;
constexpr uint32_t kD = qk::kHidden, kE = qk::kExperts, kK = qk::kTopK, kRw = qk::route::kWords, kC = qk::kPfC;
constexpr uint32_t kTm = qk::kPfTm, kMi = kernels::pf_moe::kItemM, kLd = qk::kPfRouterPitch, kRn = qk::kRouterN;
constexpr uint32_t kPool = 32, kHostPool = 8;   // distinct VRAM / host blocks behind the 512 ids

struct Dev {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence f{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  template <class T>
  l0::Mem up(const std::vector<T>& v, l0::MemKind kind = l0::MemKind::Device) {
    l0::Mem m(ctx, kind, v.size() * sizeof(T));
    imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  l0::Mem filled(size_t bytes, uint32_t pattern) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    imm.fill(m.ptr(), pattern, bytes);
    return m;
  }
  template <class T>
  std::vector<T> read(const l0::Mem& m, size_t n) {
    std::vector<T> v(n);
    imm.copy(v.data(), m.ptr(), n * sizeof(T));
    return v;
  }
  // the SiLU table the SILU_SIG binaries read (their last argument), written by pf_gemm.cl's pf_silu_table
  std::unique_ptr<l0::Mem> sig_;
  const void* sig() {
    if (!sig_) {
      sig_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(65536) * 2);
      l0::Module m(ctx, kernels::path(kernels::pf_gemm_silu_variant()));
      l0::Kernel k(m, "pf_silu_table");
      k.group_size(256);
      k.arg_ptr(0, sig_->ptr());
      run([&](l0::CmdList& l) { l.launch(k, 65536 / 256); });
    }
    return sig_->ptr();
  }
  // `add` appends one launch; run it once and wait.
  void run(const std::function<void(l0::CmdList&)>& add) {
    l0::CmdList list = l0::CmdList::regular(ctx);
    add(list);
    list.close();
    q.execute(list, &f);
    f.wait();
  }
  // The median over `reps` executions of a list of 20 back-to-back launches, in us a launch.
  double time(const std::function<void(l0::CmdList&)>& add, int reps = 9) {
    l0::CmdList list = l0::CmdList::regular(ctx);
    for (int i = 0; i < 20; ++i) add(list);
    list.close();
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      q.execute(list, &f);
      f.wait();
      t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
  }
  // A and B timed in turn (A B, B A, A B ...: lists of 10 launches, three warm-up pairs, then `pairs` pairs); the
  // medians in us a launch and the median of the pairs' B / A.
  struct Pair {
    double a, b, ratio;
  };
  Pair time_pair(const std::function<void(l0::CmdList&)>& add_a, const std::function<void(l0::CmdList&)>& add_b,
                 int pairs = 15) {
    l0::CmdList la = l0::CmdList::regular(ctx), lb = l0::CmdList::regular(ctx);
    for (int i = 0; i < 10; ++i) {
      add_a(la);
      add_b(lb);
    }
    la.close();
    lb.close();
    const auto one = [&](l0::CmdList& l) {
      const auto t0 = std::chrono::steady_clock::now();
      q.execute(l, &f);
      f.wait();
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10;
    };
    std::vector<double> ta, tb, tr;
    for (int p = 0; p < 3 + pairs; ++p) {
      double x, y;
      if (p % 2 == 0) {
        x = one(la);
        y = one(lb);
      } else {
        y = one(lb);
        x = one(la);
      }
      if (p < 3) continue;
      ta.push_back(x);
      tb.push_back(y);
      tr.push_back(y / x);
    }
    const auto med = [](std::vector<double>& v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    return {med(ta), med(tb), med(tr)};
  }
};

// One kernel of one binary, its group size set.
struct K {
  l0::Module mod;
  l0::Kernel k;
  K(Dev& d, const std::string& variant, const char* entry, uint32_t wg)   // wg 0: the binary's required size
      : mod(d.ctx, kernels::path(variant)), k(mod, entry) {
    if (wg == 0) {
      ze_kernel_properties_t kp{};
      kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
      zeKernelGetProperties(k.handle(), &kp);
      wg = kp.requiredGroupSizeX;
    }
    k.group_size(wg);
  }
  uint32_t spill() const {
    ze_kernel_properties_t pr{};
    pr.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    zeKernelGetProperties(k.handle(), &pr);
    return pr.spillMemSize;
  }
  uint32_t priv() const {
    ze_kernel_properties_t pr{};
    pr.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    zeKernelGetProperties(k.handle(), &pr);
    return pr.privateMemSize;
  }
};

// Old against new: interleaved pairs, the first round a warm-up.
void time_pair(Dev& d, const char* what, const std::function<void(l0::CmdList&)>& a,
               const std::function<void(l0::CmdList&)>& b) {
  double ta = 0, tb = 0;
  for (int r = 0; r < 3; ++r) {
    const double x = d.time(a), y = d.time(b);
    if (r > 0) {
      ta += x / 2;
      tb += y / 2;
    }
  }
  std::printf("  time %-44s old %8.1f us, new %8.1f us (x%.3f)\n", what, ta, tb, tb / ta);
}

std::vector<uint32_t> random_blocks(size_t words, uint32_t seed) {
  std::vector<uint32_t> v(words);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> sd(0.01f, 0.05f);
  for (size_t t = 0; t < words / 136; ++t) {
    uint32_t* tile = v.data() + t * 136;
    for (int i = 0; i < 128; ++i) tile[i] = rng();
    for (int i = 0; i < 8; ++i)
      tile[128 + i] = uint32_t(common::f32_to_f16(sd(rng))) | (uint32_t(common::f32_to_f16(sd(rng))) << 16);
  }
  return v;
}
std::vector<uint16_t> random_bf16(size_t n, float lo, float hi, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<uint16_t> v(n);
  for (uint16_t& e : v) e = common::f32_to_bf16(d(rng));
  return v;
}
uint32_t tmax_of(uint32_t C) { return (C * kK + kE * (kTm - 1)) / kTm + (C + kTm - 1) / kTm; }
uint32_t items_of(uint32_t C) { return (C * kK + kE * (kMi - 1)) / kMi + (C + kMi - 1) / kMi; }

std::vector<std::string> split_csv(const std::string& v, char c = ',') {
  std::vector<std::string> out;
  for (size_t a = 0, b; a <= v.size(); a = b + 1) {
    b = v.find(c, a);
    if (b == std::string::npos) b = v.size();
    out.push_back(v.substr(a, b - a));
  }
  return out;
}

// ---- 1. the route ------------------------------------------------------------------------------------------------
// Logits [kC][kLd] (the router GEMM's pitch: columns 0..511 the experts, 512 the shared gate, 513..527 zero, the rest
// NaN) by row kind m % 8.
std::vector<float> logits_rows() {
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> u(-4.f, 4.f);
  std::vector<float> lg(size_t(kC) * kLd, std::numeric_limits<float>::quiet_NaN());
  for (uint32_t m = 0; m < kC; ++m) {
    float* r = lg.data() + size_t(m) * kLd;
    for (uint32_t e = 0; e < kE; ++e) r[e] = u(rng);
    switch (m % 8) {
      case 4:   // four levels: 128-way ties
        for (uint32_t e = 0; e < kE; ++e) r[e] = 0.5f * float(rng() % 4);
        break;
      case 5:   // all equal: ids 0..9
        for (uint32_t e = 0; e < kE; ++e) r[e] = 1.0f;
        break;
      case 6: {   // fifteen equal maxima over lanes and registers, a rotating set
        const uint32_t s = m % 13;
        for (uint32_t i = 0; i < 15; ++i) r[(s + 37 * i + 16 * (i % 3)) % kE] = 6.0f;
        break;
      }
      case 7:   // three live experts: slots 3..10 are p = 0 ties
        for (uint32_t e = 0; e < kE; ++e) r[e] = -200.0f;
        r[(m * 7) % kE] = 5.0f;
        r[(m * 7 + 100) % kE] = 4.0f;
        r[(m * 7 + 301) % kE] = 5.0f;
        break;
      default:
        break;
    }
    r[kE] = u(rng);
    for (uint32_t n = kE + 1; n < kRn; ++n) r[n] = 0.0f;
  }
  return lg;
}

std::vector<uint32_t> route(Dev& d, bool timing) {
  const std::vector<float> lg = logits_rows();
  std::vector<float> compact(size_t(kC) * kRn);
  for (uint32_t m = 0; m < kC; ++m) std::copy_n(lg.begin() + size_t(m) * kLd, kRn, compact.begin() + size_t(m) * kRn);
  l0::Mem lp = d.up(lg), lc = d.up(compact), ra = d.filled(size_t(kC) * kRw * 4, 0xDEADBEEFu),
          rb = d.filled(size_t(kC) * kRw * 4, 0xDEADBEEFu);
  K nw(d, qk::pf_route_gemm_variant(), "q4_route", 16), old(d, qk::route_variant(1), "q4_route", qk::kRouteLanes);
  nw.k.arg_ptr(0, lp.ptr());
  nw.k.arg_ptr(1, ra.ptr());
  old.k.arg_ptr(0, lc.ptr());
  old.k.arg_ptr(1, rb.ptr());
  for (uint32_t C : {37u, kC}) {
    d.run([&](l0::CmdList& l) { l.launch(nw.k, 1, C); });
    d.run([&](l0::CmdList& l) { l.launch(old.k, 1, C); });
    const std::vector<uint32_t> a = d.read<uint32_t>(ra, size_t(C) * kRw), b = d.read<uint32_t>(rb, size_t(C) * kRw);
    size_t bad = 0, kinds[8] = {};
    for (uint32_t m = 0; m < C; ++m)
      if (std::memcmp(&a[size_t(m) * kRw], &b[size_t(m) * kRw], kRw * 4) != 0) {
        ++bad;
        ++kinds[m % 8];
      }
    std::printf("1. route C %u: %zu of %u rows differ from decode's (by kind 0..7: %zu %zu %zu %zu %zu %zu %zu %zu)\n", C,
                bad, C, kinds[0], kinds[1], kinds[2], kinds[3], kinds[4], kinds[5], kinds[6], kinds[7]);
    CHECK_EQ(bad, size_t(0));
    // not trivially: the all-equal row took ids 0..9, the weights are written
    for (uint32_t k = 0; k < kK; ++k) CHECK_EQ(a[size_t(5) * kRw + qk::route::kIds + k], k);
    CHECK(a[qk::route::kWeights] != 0u);
  }
  std::printf("   q4_route _P768 (one sub-group): spill %u B, private %u B\n", nw.spill(), nw.priv());
  CHECK_EQ(nw.spill(), 0u);
  if (timing)
    time_pair(d, "q4_route C 2048 (256 lanes -> one sub-group)", [&](l0::CmdList& l) { l.launch(old.k, 1, kC); },
              [&](l0::CmdList& l) { l.launch(nw.k, 1, kC); });
  return d.read<uint32_t>(ra, size_t(kC) * kRw);
}

// ---- --glue-against --------------------------------------------------------------------------------------------
// qwen4exp_pf_glue_test --glue-against <kernel dir> [--rows 2048,4096,8192] [--shapes q4m,fn] [--same 1]
// The prefill's q4_route (_P<pitch>, the walk's binary) of another kernel directory (A: main's) against this build's
// (B), no model load: at C rows for each shape set (q4m: Qwen4-35B-A3B's 256 experts top 8, pitch 512; fn: Flash-Next's
// 512 top 10, pitch 768) every word of every route row (ids, order, weights, the shared gate, the two diagnostics)
// byte-equal, and this build's _P against its own decode binary on the same logits (the prompt pass and decode route
// identically). The two arms are then timed interleaved in one process (A B, B A ...: medians of 15 pairs after a
// warm-up, as --moe-i8-against). --same 1 runs A with B's binary from this tree's kernel dir: the identical-binary
// reading, 1.00 within 1 %.
struct GlueOpts {
  std::string a_dir;
  bool same = false;
};
void glue_against(Dev& d, const GlueOpts& o, const qk::Q4Shapes& sh, uint32_t C) {
  const uint32_t E = sh.experts, RN = qk::router_n(sh), P = kernels::pf_route_slab_pitch(RN);
  std::mt19937 rng(77 + C);
  std::uniform_real_distribution<float> u(-4.f, 4.f);
  std::vector<float> lg(size_t(C) * P, std::numeric_limits<float>::quiet_NaN());
  for (uint32_t m = 0; m < C; ++m) {
    float* r = lg.data() + size_t(m) * P;
    for (uint32_t e = 0; e < E; ++e) r[e] = u(rng);
    switch (m % 8) {
      case 4:   // four levels: 128-way ties
        for (uint32_t e = 0; e < E; ++e) r[e] = 0.5f * float(rng() % 4);
        break;
      case 5:   // all equal
        for (uint32_t e = 0; e < E; ++e) r[e] = 1.0f;
        break;
      case 6: {   // fifteen equal maxima over lanes and registers, a rotating set
        const uint32_t s = m % 13;
        for (uint32_t i = 0; i < 15; ++i) r[(s + 37 * i + 16 * (i % 3)) % E] = 6.0f;
        break;
      }
      case 7:   // three live experts: the other slots are p = 0 ties
        for (uint32_t e = 0; e < E; ++e) r[e] = -200.0f;
        r[(m * 7) % E] = 5.0f;
        r[(m * 7 + 100) % E] = 4.0f;
        r[(m * 7 + 301) % E] = 5.0f;
        break;
      default:
        break;
    }
    r[E] = u(rng);
    for (uint32_t n = E + 1; n < RN; ++n) r[n] = 0.0f;
  }
  std::vector<float> compact(size_t(C) * RN);
  for (uint32_t m = 0; m < C; ++m) std::copy_n(lg.begin() + size_t(m) * P, RN, compact.begin() + size_t(m) * RN);
  const l0::Mem lp = d.up(lg), lc = d.up(compact), ra = d.filled(size_t(C) * kRw * 4, 0xDEADBEEFu),
                rb = d.filled(size_t(C) * kRw * 4, 0xDEADBEEFu), rd = d.filled(size_t(C) * kRw * 4, 0xDEADBEEFu);
  const std::string pv = qk::pf_route_gemm_variant(sh), dv = qk::route_variant(1, sh);
  const std::string ap = o.same ? kernels::path(pv) : o.a_dir + "/" + pv + ".bin";
  l0::Module ma(d.ctx, ap), mb(d.ctx, kernels::path(pv)), md(d.ctx, kernels::path(dv));
  l0::Kernel ka(ma, "q4_route"), kb(mb, "q4_route"), kd(md, "q4_route");
  ka.arg_ptr(0, lp.ptr());
  ka.arg_ptr(1, ra.ptr());
  kb.arg_ptr(0, lp.ptr());
  kb.arg_ptr(1, rb.ptr());
  kd.arg_ptr(0, lc.ptr());
  kd.arg_ptr(1, rd.ptr());
  for (l0::Kernel* k : {&ka, &kb, &kd}) {   // the walk launches by the kernel's own reqd_work_group_size
    ze_kernel_properties_t pr{};
    pr.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    zeKernelGetProperties(k->handle(), &pr);
    k->group_size(pr.requiredGroupSizeX, pr.requiredGroupSizeY, pr.requiredGroupSizeZ);
  }
  d.run([&](l0::CmdList& l) { l.launch(ka, 1, C); });
  d.run([&](l0::CmdList& l) { l.launch(kb, 1, C); });
  d.run([&](l0::CmdList& l) { l.launch(kd, 1, C); });
  const std::vector<uint32_t> a = d.read<uint32_t>(ra, size_t(C) * kRw), b = d.read<uint32_t>(rb, size_t(C) * kRw),
                              dc = d.read<uint32_t>(rd, size_t(C) * kRw);
  size_t bad = 0, bad_d = 0;
  for (uint32_t m = 0; m < C; ++m) {
    if (std::memcmp(&a[size_t(m) * kRw], &b[size_t(m) * kRw], kRw * 4) != 0) ++bad;
    if (std::memcmp(&dc[size_t(m) * kRw], &b[size_t(m) * kRw], kRw * 4) != 0) ++bad_d;
  }
  CHECK_EQ(bad, size_t(0));
  CHECK_EQ(bad_d, size_t(0));
  const Dev::Pair p = d.time_pair([&](l0::CmdList& l) { l.launch(ka, 1, C); }, [&](l0::CmdList& l) { l.launch(kb, 1, C); });
  std::printf("%s C %u: %zu rows differ from %s, %zu from decode's; q4_route %.1f -> %.1f us (%.3fx)\n", sh.name, C, bad,
              o.same ? "itself (--same)" : "the against dir", bad_d, p.a, p.b, p.ratio);
}

int glue_against(Dev& d, const GlueOpts& o, const std::vector<uint32_t>& rows, const std::vector<std::string>& shapes) {
  const auto want = [&](const char* n) { return std::find(shapes.begin(), shapes.end(), n) != shapes.end(); };
  for (const uint32_t C : rows) {
    if (want("q4m")) glue_against(d, o, qk::kQwen4Moe, C);
    if (want("fn")) glue_against(d, o, qk::kFlashNext, C);
  }
  std::printf("qwen4exp_pf_glue_test --glue-against OK\n");
  return 0;
}

// ---- 2. the gather and the gate||up ------------------------------------------------------------------------------
// One shape's expert weights (K x N): the 512 ids' blocks direct (every id its own copy of a pool block) and as the
// table row (u64 [512]; ids divisible by 5 in pinned host memory), the shared expert's int4 block.
struct Weights {
  size_t blk;   // u32 words of one expert's block
  l0::Mem all, pool, host, table, shared;
  Weights(Dev& d, uint32_t K, uint32_t N, uint32_t seed)
      : blk(size_t(N / 16) * (K / 64) * 136),
        all(d.ctx, l0::MemKind::Device, blk * kE * 4),
        pool(d.up(random_blocks(blk * kPool, seed))),
        host(d.up(random_blocks(blk * kHostPool, seed + 1), l0::MemKind::Host)),
        table(d.ctx, l0::MemKind::Device, kE * 8),
        shared(d.up(random_blocks(blk, seed + 2))) {
    std::vector<uint64_t> row(kE);
    const auto at = [](const l0::Mem& m, size_t words) { return static_cast<const uint8_t*>(m.ptr()) + words * 4; };
    for (uint32_t e = 0; e < kE; ++e) {
      const uint8_t* g = e % 5 == 0 ? at(host, blk * (e / 5 % kHostPool)) : at(pool, blk * (e % kPool));
      row[e] = reinterpret_cast<uint64_t>(g);
      d.imm.copy(const_cast<uint8_t*>(at(all, blk * e)), g, blk * 4);
    }
    d.imm.copy(table.ptr(), row.data(), row.size() * 8);
  }
  const void* w(bool tbl) const { return tbl ? table.ptr() : all.ptr(); }
};

struct Sorted {
  l0::Mem hdr, tiles, row_tok, pair_row, items;
  std::vector<uint32_t> h;   // the header
};
Sorted sort(Dev& d, const l0::Mem& rt, uint32_t C) {
  const uint32_t T = tmax_of(C), ib = items_of(C), nblk = (C + 63) / 64;
  Sorted s{d.filled(qk::pf_hdr::words() * 4, 0u), d.filled(size_t(T) * 8, 0u), d.filled(size_t(T) * kTm * 4, 0u),
           d.filled(size_t(C) * kK * 4, 0u), d.filled(size_t(ib) * 16, 0u), {}};
  l0::Mem cnt = d.filled(size_t(nblk) * kE * 4, 0u);
  const std::string sv = kernels::pf_moe_sort_mw_variant(kE, kK);
  K hist(d, sv, "pf_moe_hist", 256), scan(d, sv, "pf_moe_scan", 256), scat(d, sv, "pf_moe_scatter", 256);
  hist.k.arg_ptr(0, rt.ptr());
  hist.k.arg_ptr(1, cnt.ptr());
  hist.k.arg(2, C);
  const void* sa[5] = {cnt.ptr(), s.hdr.ptr(), s.tiles.ptr(), s.row_tok.ptr(), s.items.ptr()};
  for (uint32_t i = 0; i < 5; ++i) scan.k.arg_ptr(i, sa[i]);
  scan.k.arg(5, C);
  scan.k.arg(6, T);
  scan.k.arg(7, ib);
  const void* ca[4] = {rt.ptr(), cnt.ptr(), s.row_tok.ptr(), s.pair_row.ptr()};
  for (uint32_t i = 0; i < 4; ++i) scat.k.arg_ptr(i, ca[i]);
  scat.k.arg(4, C);
  d.run([&](l0::CmdList& l) {
    l.launch(hist.k, nblk);
    l.launch(scan.k, 1);
    l.launch(scat.k, nblk);
  });
  s.h = d.read<uint32_t>(s.hdr, qk::pf_hdr::words());
  return s;
}

void gather_gate_up(Dev& d, const Sorted& s, const l0::Mem& x, bool timing) {
  const uint32_t C = kC, T = tmax_of(C), R = T * kTm, ib = items_of(C), Rs = s.h[qk::pf_hdr::kSharedRow];
  CHECK_EQ(s.h[qk::pf_hdr::kC], C);
  const std::string pv = qk::pf_moe_variant();
  K g_old(d, pv, "q4_pf_gather", qk::kPfGatherWg), g_new(d, pv, "q4_pf_gather_routed", qk::kPfGatherWg);
  l0::Mem xa = d.filled(size_t(R) * kD * 2, 0u), xb = d.filled(size_t(R) * kD * 2, 0x7FC07FC0u);
  for (K* g : {&g_old, &g_new}) {
    g->k.arg_ptr(0, x.ptr());
    g->k.arg_ptr(1, s.hdr.ptr());
    g->k.arg_ptr(2, s.row_tok.ptr());
  }
  g_old.k.arg_ptr(3, xa.ptr());
  g_new.k.arg_ptr(3, xb.ptr());
  d.run([&](l0::CmdList& l) { l.launch(g_old.k, R); });
  d.run([&](l0::CmdList& l) { l.launch(g_new.k, R); });
  {
    const std::vector<uint16_t> a = d.read<uint16_t>(xa, size_t(R) * kD), b = d.read<uint16_t>(xb, size_t(R) * kD);
    CHECK(std::memcmp(a.data(), b.data(), size_t(Rs) * kD * 2) == 0);
    size_t poisoned = 0;
    for (size_t i = size_t(Rs) * kD; i < size_t(Rs + C) * kD; ++i) poisoned += b[i] == 0x7FC0;
    std::printf("2. gather C %u: the routed rows 0..%u bitwise q4_pf_gather's, the shared rows untouched (%s)\n", C, Rs - 1,
                poisoned == size_t(C) * kD ? "poison kept" : "WRITTEN");
    CHECK_EQ(poisoned, size_t(C) * kD);
  }
  for (bool tp : {false, true}) {
    const uint32_t inter = tp ? qk::kTpInter : qk::kInter, NG = 2 * inter, wgn = tp ? qk::kTpPfGuWgN : kernels::pf_moe::kQ4WgN;
    const Weights W(d, kD, NG, tp ? 300 : 200);
    for (bool tbl : {false, true}) {
      const std::string vo = kernels::pf_moe_q4gemm_variant(kD, NG, true, tbl);
      const std::string vn = tp ? qk::tp_pf_moe_gu_variant(tbl) : qk::pf_moe_gu_variant(tbl);
      // the work-group: 16 x WGN lanes, WGN = the columns a work-group / 32 (NB 2 atoms of 16 columns a sub-group)
      K o(d, vo, "pf_moe_q4gemm", wgn / 2), n(d, vn, "pf_moe_q4gemm", wgn / 2);
      if (tbl) {
        o.k.indirect_host();
        n.k.indirect_host();
      }
      l0::Mem ha = d.filled(size_t(R) * inter * 2, 0u), hb = d.filled(size_t(R) * inter * 2, 0u);
      const void* oa[5] = {s.items.ptr(), xa.ptr(), W.w(tbl), W.shared.ptr(), ha.ptr()};
      const void* na[8] = {s.items.ptr(), xb.ptr(), W.w(tbl), W.shared.ptr(), hb.ptr(), x.ptr(), s.hdr.ptr(), d.sig()};
      for (uint32_t i = 0; i < 5; ++i) o.k.arg_ptr(i, oa[i]);
      for (uint32_t i = 0; i < 8; ++i) n.k.arg_ptr(i, na[i]);
      d.run([&](l0::CmdList& l) { l.launch(o.k, NG / wgn, ib); });
      d.run([&](l0::CmdList& l) { l.launch(n.k, NG / wgn, ib); });
      const std::vector<uint16_t> a = d.read<uint16_t>(ha, size_t(Rs + C) * inter),
                                  b = d.read<uint16_t>(hb, size_t(Rs + C) * inter);
      size_t bad = 0;
      for (size_t r = 0; r < size_t(Rs) + C; ++r) bad += std::memcmp(&a[r * inter], &b[r * inter], inter * 2) != 0;
      const bool written = std::any_of(a.begin() + size_t(Rs) * inter, a.end(), [](uint16_t v) { return v != 0; });
      std::printf("   %s: %zu of %u rows (routed + the shared expert's %u tokens) differ from %s; spill %u B (old %u B)\n",
                  vn.c_str(), bad, Rs + C, C, vo.c_str(), n.spill(), o.spill());
      CHECK_EQ(bad, size_t(0));
      CHECK(written);
      // (the plain binaries spill - 256 GRF, IGC's retry; the _SHX ones are timed against them below)
      const std::string card = std::string(tp ? "tp card" : "one card") + (tbl ? " _TBL" : "");
      if (timing)
        time_pair(d, (card + " gate||up (_SHX)").c_str(), [&](l0::CmdList& l) { l.launch(o.k, NG / wgn, ib); },
                  [&](l0::CmdList& l) { l.launch(n.k, NG / wgn, ib); });
      // 4. the register plan (direct only): the _SHX binary against its _DB twin, the same arguments
      if (!tbl) {
        K db(d, vn + "_DB", "pf_moe_q4gemm", wgn / 2);
        l0::Mem hc = d.filled(size_t(R) * inter * 2, 0u);
        for (uint32_t i = 0; i < 8; ++i) db.k.arg_ptr(i, i == 4 ? hc.ptr() : na[i]);
        d.run([&](l0::CmdList& l) { l.launch(db.k, NG / wgn, ib); });
        const std::vector<uint16_t> c = d.read<uint16_t>(hc, size_t(R) * inter),
                                    bn = d.read<uint16_t>(hb, size_t(R) * inter);
        size_t bad_db = 0;
        for (size_t i = 0; i < c.size(); ++i) bad_db += c[i] != bn[i];
        std::printf("4. %s: %zu of %zu words differ from the _DB twin; spill %u B (_DB %u B)\n", vn.c_str(), bad_db,
                    c.size(), n.spill(), db.spill());
        CHECK_EQ(bad_db, size_t(0));
        CHECK_EQ(n.spill(), 0u);
        if (timing)
          time_pair(d, (card + " gate||up register plan").c_str(),
                    [&](l0::CmdList& l) { l.launch(db.k, NG / wgn, ib); },
                    [&](l0::CmdList& l) { l.launch(n.k, NG / wgn, ib); });
      }
      // the _AIX binary (one card only): every row from x through row_tok, no gather; the whole h bitwise the gathered form
      if (!tp) {
        K ix(d, vo + "_AIX", "pf_moe_q4gemm", 128);
        if (tbl) ix.k.indirect_host();
        l0::Mem hi = d.filled(size_t(R) * inter * 2, 0u);
        const void* ia[7] = {s.items.ptr(), x.ptr(), W.w(tbl), W.shared.ptr(), hi.ptr(), s.row_tok.ptr(), d.sig()};
        for (uint32_t i = 0; i < 7; ++i) ix.k.arg_ptr(i, ia[i]);
        d.run([&](l0::CmdList& l) { l.launch(ix.k, NG / 256, ib); });
        const std::vector<uint16_t> c = d.read<uint16_t>(hi, size_t(Rs + C) * inter);
        size_t bad_ix = 0;
        for (size_t r = 0; r < size_t(Rs) + C; ++r) bad_ix += std::memcmp(&a[r * inter], &c[r * inter], inter * 2) != 0;
        std::printf("   %s_AIX: %zu of %u rows differ from %s; spill %u B\n", vo.c_str(), bad_ix, Rs + C, vo.c_str(), ix.spill());
        CHECK_EQ(bad_ix, size_t(0));
        if (timing) {
          time_pair(d, (card + " gather + _SHX vs _AIX").c_str(),
                    [&](l0::CmdList& l) {
                      if (!tbl) l.launch(g_new.k, R);
                      l.launch(n.k, NG / wgn, ib);
                    },
                    [&](l0::CmdList& l) { l.launch(ix.k, NG / 256, ib); });
        }
      }
      if (timing && !tbl) {
        const std::string what = card + " gather + gate||up";
        time_pair(d, what.c_str(),
                  [&](l0::CmdList& l) {
                    l.launch(g_old.k, R);
                    l.launch(o.k, NG / wgn, ib);
                  },
                  [&](l0::CmdList& l) {
                    l.launch(g_new.k, R);
                    l.launch(n.k, NG / wgn, ib);
                  });
      }
    }
  }
  std::printf("   q4_pf_gather_routed: spill %u B\n", g_new.spill());
  CHECK_EQ(g_new.spill(), 0u);
  if (timing)
    time_pair(d, "gather C 2048 (all rows -> routed rows)", [&](l0::CmdList& l) { l.launch(g_old.k, R); },
              [&](l0::CmdList& l) { l.launch(g_new.k, R); });
}

// The _AIX gate||up at the wide chunk (4096 rows: the routes and x of the 2048 repeated), direct experts: the gathered
// form's h on every row bitwise, and the gather + _SHX against it.
void gate_up_wide(Dev& d, const std::vector<uint32_t>& routes, const std::vector<uint16_t>& xh) {
  constexpr uint32_t C = 2 * kC;
  const uint32_t T = tmax_of(C), R = T * kTm, ib = items_of(C), NG = 2 * qk::kInter, wgn = kernels::pf_moe::kQ4WgN;
  std::vector<uint32_t> r2(routes);
  r2.insert(r2.end(), routes.begin(), routes.end());
  std::vector<uint16_t> x2(xh);
  x2.insert(x2.end(), xh.begin(), xh.end());
  const l0::Mem rt = d.up(r2), x = d.up(x2);
  const Sorted s = sort(d, rt, C);
  const Weights W(d, kD, NG, 200);
  const std::string pv = qk::pf_moe_variant();
  K g(d, pv, "q4_pf_gather_routed", qk::kPfGatherWg), gu(d, qk::pf_moe_gu_variant(false), "pf_moe_q4gemm", wgn / 2),
      ix(d, kernels::pf_moe_q4gemm_variant(kD, NG, true, false) + "_AIX", "pf_moe_q4gemm", 128);
  l0::Mem xg = d.filled(size_t(R) * kD * 2, 0u), ha = d.filled(size_t(R) * qk::kInter * 2, 0u),
          hb = d.filled(size_t(R) * qk::kInter * 2, 0u);
  g.k.arg_ptr(0, x.ptr());
  g.k.arg_ptr(1, s.hdr.ptr());
  g.k.arg_ptr(2, s.row_tok.ptr());
  g.k.arg_ptr(3, xg.ptr());
  const void* na[8] = {s.items.ptr(), xg.ptr(), W.w(false), W.shared.ptr(), ha.ptr(), x.ptr(), s.hdr.ptr(), d.sig()};
  for (uint32_t i = 0; i < 8; ++i) gu.k.arg_ptr(i, na[i]);
  const void* ia[7] = {s.items.ptr(), x.ptr(), W.w(false), W.shared.ptr(), hb.ptr(), s.row_tok.ptr(), d.sig()};
  for (uint32_t i = 0; i < 7; ++i) ix.k.arg_ptr(i, ia[i]);
  d.run([&](l0::CmdList& l) {
    l.launch(g.k, R);
    l.launch(gu.k, NG / wgn, ib);
  });
  d.run([&](l0::CmdList& l) { l.launch(ix.k, NG / 256, ib); });
  const uint32_t Rs = s.h[qk::pf_hdr::kSharedRow], inter = qk::kInter;
  const std::vector<uint16_t> a = d.read<uint16_t>(ha, size_t(Rs + C) * inter), b = d.read<uint16_t>(hb, size_t(Rs + C) * inter);
  size_t bad = 0;
  for (size_t r = 0; r < size_t(Rs) + C; ++r) bad += std::memcmp(&a[r * inter], &b[r * inter], inter * 2) != 0;
  std::printf("   _AIX at C %u: %zu of %u rows differ from the gathered form\n", C, bad, Rs + C);
  CHECK_EQ(bad, size_t(0));
  time_pair(d, "one card C 4096 gather + _SHX vs _AIX",
            [&](l0::CmdList& l) {
              l.launch(g.k, R);
              l.launch(gu.k, NG / wgn, ib);
            },
            [&](l0::CmdList& l) { l.launch(ix.k, NG / 256, ib); });
}

// ---- 3. the combines ---------------------------------------------------------------------------------------------
void combines(Dev& d, const l0::Mem& rt, const Sorted& s, bool timing) {
  const uint32_t C = kC, R = tmax_of(C) * kTm;
  {
    const l0::Mem y = d.up(random_bf16(size_t(R) * kD, -1.f, 1.f, 400));
    l0::Mem oa = d.filled(size_t(C) * kD * 2, 0u), ob = d.filled(size_t(C) * kD * 2, 0u);
    K o(d, qk::pf_moe_variant() + "_C1", "q4_pf_moe_combine", 256), n(d, qk::pf_moe_variant(), "q4_pf_moe_combine", 64);
    for (K* k : {&o, &n}) {
      k->k.arg_ptr(0, rt.ptr());
      k->k.arg_ptr(1, s.hdr.ptr());
      k->k.arg_ptr(2, s.pair_row.ptr());
      k->k.arg_ptr(3, y.ptr());
      k->k.arg(5, C);
    }
    o.k.arg_ptr(4, oa.ptr());
    n.k.arg_ptr(4, ob.ptr());
    d.run([&](l0::CmdList& l) { l.launch(o.k, kD / 256, C); });
    d.run([&](l0::CmdList& l) { l.launch(n.k, kD / qk::kPfCombineCols, C); });
    const std::vector<uint16_t> a = d.read<uint16_t>(oa, size_t(C) * kD), b = d.read<uint16_t>(ob, size_t(C) * kD);
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
    std::printf("3. q4_pf_moe_combine C %u: %zu of %zu words differ from the one-column form; spill %u B\n", C, bad,
                a.size(), n.spill());
    CHECK_EQ(bad, size_t(0));
    CHECK(std::any_of(a.begin(), a.end(), [](uint16_t v) { return v != 0; }));
    CHECK_EQ(n.spill(), 0u);
    if (timing)
      time_pair(d, "q4_pf_moe_combine C 2048", [&](l0::CmdList& l) { l.launch(o.k, kD / 256, C); },
                [&](l0::CmdList& l) { l.launch(n.k, kD / qk::kPfCombineCols, C); });
  }
  {
    const l0::Mem y = d.up(random_bf16(size_t(R) * kD, -3.f, 3.f, 500));
    l0::Mem oa = d.filled(size_t(C) * kD * 2, 0u), ob = d.filled(size_t(C) * kD * 2, 0u);
    K o(d, qk::tp_pf_combine_variant() + "_C1", "q4_pf_moe_combine_tp", 256),
        n(d, qk::tp_pf_combine_variant(), "q4_pf_moe_combine_tp", 64);
    for (K* k : {&o, &n}) {
      k->k.arg_ptr(0, rt.ptr());
      k->k.arg_ptr(1, s.hdr.ptr());
      k->k.arg_ptr(2, s.pair_row.ptr());
      k->k.arg_ptr(3, y.ptr());
      k->k.arg(5, C);
    }
    o.k.arg_ptr(4, oa.ptr());
    n.k.arg_ptr(4, ob.ptr());
    d.run([&](l0::CmdList& l) { l.launch(o.k, kD / 256, C); });
    d.run([&](l0::CmdList& l) { l.launch(n.k, kD / qk::kPfCombineCols, C); });
    const std::vector<uint16_t> a = d.read<uint16_t>(oa, size_t(C) * kD), b = d.read<uint16_t>(ob, size_t(C) * kD);
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
    std::printf("   q4_pf_moe_combine_tp C %u: %zu of %zu words differ from the one-column form; spill %u B\n", C, bad,
                a.size(), n.spill());
    CHECK_EQ(bad, size_t(0));
    CHECK(std::any_of(a.begin(), a.end(), [](uint16_t v) { return v != 0; }));
    CHECK_EQ(n.spill(), 0u);
    if (timing)
      time_pair(d, "q4_pf_moe_combine_tp C 2048 (tp card)", [&](l0::CmdList& l) { l.launch(o.k, kD / 256, C); },
                [&](l0::CmdList& l) { l.launch(n.k, kD / qk::kPfCombineCols, C); });
  }
}

// ---- 4. the downs on the register plan -----------------------------------------------------------------------------
// One card's bf16 down 640 x 2560 and a tp card's 320 x 2560 (direct) against their _DB twins over the same
// h rows (random bf16; every sorted row of the chunk) - every output word.
void downs(Dev& d, const Sorted& s, bool timing) {
  const uint32_t C = kC, R = tmax_of(C) * kTm, ib = items_of(C), wgn = kernels::pf_moe::kQ4WgN;
  for (bool tp : {false, true}) {
    const uint32_t inter = tp ? qk::kTpInter : qk::kInter, ob = 2;
    const Weights W(d, inter, kD, tp ? 310 : 210);
    const l0::Mem h = d.up(random_bf16(size_t(R) * inter, -1.f, 1.f, tp ? 710 : 700));
    {
      const std::string vn = tp ? qk::tp_pf_moe_dn_variant(false) : kernels::pf_moe_q4gemm_variant(inter, kD, false);
      K o(d, vn + "_DB", "pf_moe_q4gemm", wgn / 2), n(d, vn, "pf_moe_q4gemm", wgn / 2);
      l0::Mem ya = d.filled(size_t(R) * kD * ob, 0u), yb = d.filled(size_t(R) * kD * ob, 0u);
      const void* args[4] = {s.items.ptr(), h.ptr(), W.w(false), W.shared.ptr()};
      for (uint32_t i = 0; i < 4; ++i) {
        o.k.arg_ptr(i, args[i]);
        n.k.arg_ptr(i, args[i]);
      }
      o.k.arg_ptr(4, ya.ptr());
      n.k.arg_ptr(4, yb.ptr());
      d.run([&](l0::CmdList& l) { l.launch(o.k, kD / wgn, ib); });
      d.run([&](l0::CmdList& l) { l.launch(n.k, kD / wgn, ib); });
      const std::vector<uint32_t> a = d.read<uint32_t>(ya, size_t(R) * kD * ob / 4),
                                  b = d.read<uint32_t>(yb, size_t(R) * kD * ob / 4);
      size_t bad = 0;
      for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
      std::printf("4. %s: %zu of %zu words differ from the _DB twin; spill %u B (_DB %u B)\n", vn.c_str(), bad, a.size(),
                  n.spill(), o.spill());
      CHECK_EQ(bad, size_t(0));
      CHECK(std::any_of(a.begin(), a.end(), [](uint32_t v) { return v != 0; }));
      CHECK_EQ(n.spill(), 0u);
      if (timing) {
        const std::string what = std::string(tp ? "tp card" : "one card") + " down register plan";
        time_pair(d, what.c_str(), [&](l0::CmdList& l) { l.launch(o.k, kD / wgn, ib); },
                  [&](l0::CmdList& l) { l.launch(n.k, kD / wgn, ib); });
      }
    }
  }
}
// ---- --q4m ------------------------------------------------------------------------------------------------------
// The one-card expert GEMMs at a 4096-row chunk, Qwen4-35B-A3B's (hidden 2048, inter 512, 256 experts top 8) and
// Flash-Next's (2560, 640, 512 top 10), each with its shared expert: the bound gate||up (_AIX) and down against their
// _CVT0 builds (pf_moe_q4gemm.cl Q4_CVT 0, the int4 conversion they replaced) on the same random int4 blocks and bf16
// rows - every output word, and the time (A then B, twice), TFLOP/s over the useful rows. Routes: random top-k, then
// even (token t's slot j to expert (k t + j) mod E: Qwen4-35B-A3B's 128 rows an expert, no padded row); the host sort's
// 64-row items.
void q4m(Dev& d, const moe_ref::Shape& sh, uint32_t gu_wg, bool even) {
  constexpr uint32_t C = 4096;
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I;
  std::mt19937 rng(C);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    if (!even) std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j)
      routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = even ? (TK * t + j) % E : ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  const std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  uint32_t computed = 0, half = 0;
  for (size_t j = 0; j < it.size(); j += 4) {
    computed += it[j + 2];
    half += it[j + 2] == 32;
  }
  const double useful = double(C) * (TK + 1);
  std::printf("hidden %u, inter %u, %u experts top %u, C %u, %s routes: %.0f useful rows, %u computed, %zu items (%u "
              "of 32 rows)\n", D, I, E, TK, C, even ? "even" : "random", useful, computed, it.size() / 4, half);
  const uint32_t rows = st.rows_used(), n_it = uint32_t(it.size() / 4);
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 43)), h = d.up(random_bf16(size_t(rows) * I, -1.0f, 1.0f, 44));
  const l0::Mem wgu = d.up(random_blocks(sh.gate_up_words() * (E + 1), 4097)),
                wdn = d.up(random_blocks(sh.down_words() * (E + 1), 4098));
  l0::Mem oa = d.filled(size_t(rows) * D * 2, 0u), ob = d.filled(size_t(rows) * D * 2, 0u);
  for (const bool gu : {true, false}) {
    const std::string v = gu ? kernels::pf_moe_q4gemm_variant(D, NG, true) + "_AIX" : kernels::pf_moe_q4gemm_variant(I, D, false);
    const uint32_t wg = gu ? gu_wg : 128, gx = gu ? NG / (2 * gu_wg) : D / 256, K_ = gu ? D : I, N_ = gu ? NG : D;
    K a(d, v + "_CVT0", "pf_moe_q4gemm", wg), b(d, v, "pf_moe_q4gemm", wg);
    for (K* k : {&a, &b}) {
      const l0::Mem& out = k == &a ? oa : ob;
      if (gu) {
        const void* arg[] = {items.ptr(), x.ptr(), wgu.ptr(), wgu.as<uint32_t>() + E * sh.gate_up_words(), out.ptr(),
                             row_tok.ptr(), d.sig()};
        for (uint32_t i = 0; i < std::size(arg); ++i) k->k.arg_ptr(i, arg[i]);
      } else {
        const void* arg[] = {items.ptr(), h.ptr(), wdn.ptr(), wdn.as<uint32_t>() + E * sh.down_words(), out.ptr()};
        for (uint32_t i = 0; i < std::size(arg); ++i) k->k.arg_ptr(i, arg[i]);
      }
    }
    d.run([&](l0::CmdList& l) { l.launch(a.k, gx, n_it); });
    d.run([&](l0::CmdList& l) { l.launch(b.k, gx, n_it); });
    const size_t n = size_t(rows) * (gu ? I : D);
    const std::vector<uint16_t> va = d.read<uint16_t>(oa, n), vb = d.read<uint16_t>(ob, n);
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) bad += va[i] != vb[i];
    double ta = 0, tb = 0;
    for (int r = 0; r < 2; ++r) {
      ta += d.time([&](l0::CmdList& l) { l.launch(a.k, gx, n_it); }) / 2;
      tb += d.time([&](l0::CmdList& l) { l.launch(b.k, gx, n_it); }) / 2;
    }
    const auto tf = [&](double us) { return useful * K_ * N_ * 2 / (us * 1e-6) / 1e12; };
    std::printf("  %-40s %7.1f us (%5.1f TFLOP/s) against _CVT0 %7.1f us (%5.1f): x%.3f; %zu of %zu words differ; "
                "spill %u B\n", v.c_str(), tb, tf(tb), ta, tf(ta), tb / ta, bad, n, b.spill());
    CHECK_EQ(bad, size_t(0));
  }
}

// ---- --moe-i8 ---------------------------------------------------------------------------------------------------
// The int8 pass's experts on the int8 DPAS (pf_moe_i8.cl) against the bf16 pass's, through the expert tier's table
// row, random top-k routes, at C rows: A the bf16 gate||up (from kQ4AixMinRows rows the walk's _AIX binary where it
// is built, else q4_pf_gather_routed + the _SHX binary) and down; B pf_moe_i8_quant + pf_moe_i8_gu writing bf16 h +
// the bf16 down; C pf_moe_i8_quant + pf_moe_i8_gu writing int8 h + pf_moe_i8_dn. The time of each sequence (interleaved
// pairs after a warm-up round), and B's and C's down rows against A's: the median and worst row cosine, the relL2.
// A tp card's down runs over every row here (the walk's combine down past 1024 rows is the same in A and C).
void moe_i8(Dev& d, moe_ref::Shape sh, const qk::Q4Shapes& qs, uint32_t C, bool tp) {
  if (tp) sh.inter = qk::tp_inter(qs);
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I, G = D / 64;
  std::mt19937 rng(C);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  while ((it.size() / 4) % qk::kPfMoeI8Wgm != 0)   // the scan pads NONE to a multiple of WGM (the i8 kernels pair items)
    for (int w = 0; w < 4; ++w) it.push_back(pf_moe_ref::kNone);
  const uint32_t n_it = uint32_t(it.size() / 4), T = pf_moe_ref::tmax(sh, C), RT = T * kTm, rows = st.rows_used();
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok), hdr = d.up(st.hdr);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 43));
  const l0::Mem wgu = d.up(random_blocks(sh.gate_up_words() * (E + 1), 4097)),
                wdn = d.up(random_blocks(sh.down_words() * (E + 1), 4098));
  std::vector<uint64_t> rg(E), rd(E);
  for (uint32_t e = 0; e < E; ++e) {
    rg[e] = reinterpret_cast<uint64_t>(wgu.as<uint32_t>() + size_t(e) * sh.gate_up_words());
    rd[e] = reinterpret_cast<uint64_t>(wdn.as<uint32_t>() + size_t(e) * sh.down_words());
  }
  const l0::Mem tg = d.up(rg), td = d.up(rd);
  const void* gsh = wgu.as<uint32_t>() + size_t(E) * sh.gate_up_words();
  const void* dsh = wdn.as<uint32_t>() + size_t(E) * sh.down_words();
  l0::Mem xq = d.filled(size_t(C) * (D + G * 4), 0u), xg = d.filled(size_t(RT) * D * 2, 0u),
          h = d.filled(size_t(RT) * I * 2, 0u), hq = d.filled(size_t(RT) * I + size_t(RT) * (I / 64) * 4, 0u);
  l0::Mem ya = d.filled(size_t(RT) * D * 2, 0u), yb = d.filled(size_t(RT) * D * 2, 0u), yc = d.filled(size_t(RT) * D * 2, 0u);
  void* xs = xq.as<uint8_t>() + size_t(C) * D;
  void* hs = hq.as<uint8_t>() + size_t(RT) * I;
  const bool aix = C >= kernels::pf_moe::kQ4AixMinRows && (tp ? qk::tp_pf_moe_gu_aix(qs) : qk::pf_moe_gu_aix(qs));
  const uint32_t wgn = tp ? qk::kTpPfGuWgN : kernels::pf_moe::kQ4WgN;
  const uint32_t aix_cols = tp ? qk::tp_pf_moe_gu_aix_cols(qs) : qk::pf_moe_gu_aix_cols(qs);
  const uint32_t i8wgm = 1, i8wgn = qk::pf_moe_i8_gu_cols(E, NG) / 32;   // the gate||up's geometry (the walk's)
  const uint32_t dnwgm = qk::kPfMoeI8Wgm, dnwgn = qk::kPfMoeI8DnCols / 32;   // the down's
  const std::string sfx = "_K" + std::to_string(D) + "_N" + std::to_string(NG) + "_TBL";
  K quant(d, "pf_moe_i8gu" + sfx, "pf_moe_i8_quant", 64),
      gat(d, qk::pf_moe_variant(qs), "q4_pf_gather_routed", 64),
      gu(d, aix ? (tp ? qk::tp_pf_moe_gu_aix_variant(true, qs) : qk::pf_moe_gu_aix_variant(true, qs))
                : (tp ? qk::tp_pf_moe_gu_variant(true, qs) : qk::pf_moe_gu_variant(true, qs)),
         "pf_moe_q4gemm", aix ? aix_cols / 2 : wgn / 2),
      dn(d, tp ? qk::tp_pf_moe_dn_variant(true, qs) : kernels::pf_moe_q4gemm_variant(I, D, false, true), "pf_moe_q4gemm",
         128),
      gb(d, "pf_moe_i8gu" + sfx, "pf_moe_i8_gu", 0),   // WGR row sub-groups a column block where it has them
      gc(d, "pf_moe_i8gu" + sfx, "pf_moe_i8_gu", 0),
      dc(d, "pf_moe_i8dn_K" + std::to_string(I) + "_N" + std::to_string(D) + "_TBL", "pf_moe_i8_dn", 0);
  const auto args = [](K& k, std::initializer_list<const void*> a) {
    uint32_t i = 0;
    for (const void* p : a) k.k.arg_ptr(i++, p);
  };
  args(quant, {x.ptr(), xq.ptr(), xs});
  quant.k.arg(3, C);
  args(gat, {x.ptr(), hdr.ptr(), row_tok.ptr(), xg.ptr()});
  if (aix)
    args(gu, {items.ptr(), x.ptr(), tg.ptr(), gsh, h.ptr(), row_tok.ptr(), d.sig()});
  else
    args(gu, {items.ptr(), xg.ptr(), tg.ptr(), gsh, h.ptr(), x.ptr(), hdr.ptr(), d.sig()});
  args(dn, {items.ptr(), h.ptr(), td.ptr(), dsh, ya.ptr()});
  for (K* k : {&gb, &gc}) {
    args(*k, {items.ptr(), xq.ptr(), xs, tg.ptr(), gsh, h.ptr(), hq.ptr(), hs, row_tok.ptr()});
    k->k.arg(9, k == &gb ? 2u : 0u);
    k->k.arg_ptr(10, d.sig());
  }
  args(dc, {items.ptr(), hq.ptr(), hs, td.ptr(), dsh, yc.ptr()});
  for (K* k : {&gu, &dn, &gb, &gc, &dc}) k->k.indirect_host();
  const uint32_t gx = aix ? NG / aix_cols : NG / wgn;
  const auto a_gu = [&](l0::CmdList& l) {
    if (!aix) l.launch(gat.k, T * kTm);
    l.launch(gu.k, gx, n_it);
  };
  const auto a_dn = [&](l0::CmdList& l) { l.launch(dn.k, D / 256, n_it); };
  const uint32_t i8y = (n_it + i8wgm - 1) / i8wgm;   // the gate||up's grid y: items / its WGM
  const uint32_t dny = (n_it + dnwgm - 1) / dnwgm;   // the down's grid y: items / its WGM
  const auto b_gu = [&](l0::CmdList& l) {
    l.launch(quant.k, (C + 3) / 4);
    l.launch(gb.k, NG / (32 * i8wgn), i8y);
  };
  const auto c_gu = [&](l0::CmdList& l) {
    l.launch(quant.k, (C + 3) / 4);
    l.launch(gc.k, NG / (32 * i8wgn), i8y);
  };
  const auto c_dn = [&](l0::CmdList& l) { l.launch(dc.k, D / (32 * dnwgn), dny); };
  d.run([&](l0::CmdList& l) { a_gu(l); a_dn(l); });
  const std::vector<uint16_t> va = d.read<uint16_t>(ya, size_t(RT) * D);
  d.run([&](l0::CmdList& l) { b_gu(l); });
  dn.k.arg_ptr(4, yb.ptr());
  d.run([&](l0::CmdList& l) { a_dn(l); });
  dn.k.arg_ptr(4, ya.ptr());
  const std::vector<uint16_t> vb = d.read<uint16_t>(yb, size_t(RT) * D);
  d.run([&](l0::CmdList& l) { c_gu(l); c_dn(l); });
  const std::vector<uint16_t> vc = d.read<uint16_t>(yc, size_t(RT) * D);
  const auto cmp = [&](const std::vector<uint16_t>& v, double& med, double& worst, double& rel) {
    std::vector<double> cs;
    double num = 0, den = 0;
    for (uint32_t r = 0; r < rows; ++r) {
      if (st.row_tok[r] == pf_moe_ref::kNone) continue;
      double ab = 0, aa = 0, bb = 0;
      for (uint32_t c = 0; c < D; ++c) {
        const double p = common::bf16_to_f32(va[size_t(r) * D + c]), q = common::bf16_to_f32(v[size_t(r) * D + c]);
        ab += p * q;
        aa += p * p;
        bb += q * q;
        num += (p - q) * (p - q);
      }
      den += aa;
      if (aa > 0 && bb > 0) cs.push_back(ab / std::sqrt(aa * bb));
    }
    std::sort(cs.begin(), cs.end());
    med = cs.empty() ? 0 : cs[cs.size() / 2];
    worst = cs.empty() ? 0 : cs.front();
    rel = den > 0 ? std::sqrt(num / den) : 0;
  };
  double mb, wb, rb, mc, wc, rc;
  cmp(vb, mb, wb, rb);
  cmp(vc, mc, wc, rc);
  std::printf("%s%s C %u (%u items, %s): B int8 gate||up, bf16 h: row cosine median %.6f worst %.6f relL2 %.4f; "
              "C int8 h + int8 down: median %.6f worst %.6f relL2 %.4f; spill gu %u dn %u B\n",
              qs.name, tp ? " tp card" : "", C, n_it, aix ? "_AIX" : "gather + _SHX", mb, wb, rb, mc, wc, rc,
              gc.spill(), dc.spill());
  CHECK(mc > 0.99);
  time_pair(d, "gate||up: bf16 (A) against int8, bf16 h (B)", a_gu, b_gu);
  time_pair(d, "gate||up: bf16 (A) against int8, int8 h (C)", a_gu, c_gu);
  time_pair(d, "down: bf16 (A) against int8 (C)", a_dn, c_dn);
  time_pair(d, "gate||up + down: A against C", [&](l0::CmdList& l) { a_gu(l); a_dn(l); },
            [&](l0::CmdList& l) { c_gu(l); c_dn(l); });
  std::printf("    pf_moe_i8_quant %8.1f us\n", d.time([&](l0::CmdList& l) { l.launch(quant.k, (C + 3) / 4); }));
}

// ---- --moe-i8-against -------------------------------------------------------------------------------------------
// qwen4exp_pf_glue_test --moe-i8-against <kernel dir> [--rows 2048,4096,8192] [--shapes q4m,fn,q4m-tp,fn-tp]
//     [--b-dir D] [--a-geom GWGMxGWGNxDWGMxDWGN] [--b-geom ...] [--same 1] [--check 0]
// The int8 experts (pf_moe_i8.cl) of another kernel directory (A: main's binaries and grid geometry) against this
// build's (B), no model load: at C rows, one card's and a tp card's shapes, the int8 h and scales (hq, hs), the bf16 h
// and the down rows must be byte-equal over the sort's item list and over the same list without its last item (the
// other parity of the count: a pair of items whose second is NONE), the quant's xq and xs byte-equal, and the quant,
// the gate||up and the down are timed in turn
// (A B, B A ...: medians of 15 pairs after a warm-up, the median pair's B / A). --b-dir takes B's binaries from
// another directory where it has them (an ablation's), --a-geom / --b-geom set a grid geometry (the gate||up's and
// the down's row and column sub-groups a work-group), --same runs A with B's, --check 0 skips the byte check. A is
// this tree's own kernel dir with --same 1: the identical-binary reading, 1.00 within 1 %. The items are padded with
// NONE to a multiple of kPfMoeI8Wgm as the scan does.
// An arm's grid geometry: the gate||up's and the down's row sub-groups (WGM) and column sub-groups (WGN) a work-group.
// The gate||up's work-group size is its binary's own (WGR row sub-groups an item where it has them).
struct I8Geom {
  uint32_t gwgm, gwgn, dwgm, dwgn;
};
struct I8Opts {
  std::string a_dir, b_dir;   // b_dir empty: this tree's kernels
  bool a_geom_set = false, b_geom_set = false, check = true, same = false;   // same: A runs B's geometry
  I8Geom a_geom{}, b_geom{};
};
void moe_i8_against(Dev& d, const I8Opts& o, moe_ref::Shape sh, const qk::Q4Shapes& qs, uint32_t C, bool tp) {
  const std::string& dir = o.a_dir;
  if (tp) sh.inter = qk::tp_inter(qs);
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I, G = D / 64;
  std::mt19937 rng(C);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  const uint32_t n_raw = uint32_t(it.size() / 4);
  while ((it.size() / 4) % qk::kPfMoeI8Wgm != 0)
    for (int w = 0; w < 4; ++w) it.push_back(pf_moe_ref::kNone);
  const uint32_t n_it = uint32_t(it.size() / 4), T = pf_moe_ref::tmax(sh, C), RT = T * kTm;
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 43));
  const l0::Mem wgu = d.up(random_blocks(sh.gate_up_words() * (E + 1), 4097)),
                wdn = d.up(random_blocks(sh.down_words() * (E + 1), 4098));
  std::vector<uint64_t> rg(E), rd(E);
  for (uint32_t e = 0; e < E; ++e) {
    rg[e] = reinterpret_cast<uint64_t>(wgu.as<uint32_t>() + size_t(e) * sh.gate_up_words());
    rd[e] = reinterpret_cast<uint64_t>(wdn.as<uint32_t>() + size_t(e) * sh.down_words());
  }
  const l0::Mem tg = d.up(rg), td = d.up(rd);
  const void* gsh = wgu.as<uint32_t>() + size_t(E) * sh.gate_up_words();
  const void* dsh = wdn.as<uint32_t>() + size_t(E) * sh.down_words();
  l0::Mem xq = d.filled(size_t(C) * (D + G * 4), 0u), h[2] = {d.filled(size_t(RT) * I * 2, 0u), d.filled(size_t(RT) * I * 2, 0u)},
          hq[2] = {d.filled(size_t(RT) * I + size_t(RT) * (I / 64) * 4, 0u),
                   d.filled(size_t(RT) * I + size_t(RT) * (I / 64) * 4, 0u)},
          yc[2] = {d.filled(size_t(RT) * D * 2, 0u), d.filled(size_t(RT) * D * 2, 0u)};
  void* xs = xq.as<uint8_t>() + size_t(C) * D;
  void* hs[2] = {hq[0].as<uint8_t>() + size_t(RT) * I, hq[1].as<uint8_t>() + size_t(RT) * I};
  const std::string gv = "pf_moe_i8gu_K" + std::to_string(D) + "_N" + std::to_string(NG) + "_TBL";
  const std::string dv = "pf_moe_i8dn_K" + std::to_string(I) + "_N" + std::to_string(D) + "_TBL";
  // main's geometry (A: the gate||up's columns a work-group as this build's, the down two items of 32 columns a
  // work-group); this build's (B): qwen4exp_kernels.h's and src/kernels/CMakeLists.txt's
  const I8Geom g1{1u, qk::pf_moe_i8_gu_cols(E, NG) / 32, 2u, 1u},
               g2{1u, qk::pf_moe_i8_gu_cols(E, NG) / 32, qk::kPfMoeI8Wgm, qk::kPfMoeI8DnCols / 32};
  const I8Geom gb = o.b_geom_set ? o.b_geom : g2;
  const I8Geom ga = o.same ? gb : o.a_geom_set ? o.a_geom : g1;
  const auto bin = [&](const std::string& v, const std::string& from) {   // another dir's binary where it has one
    const std::string f = from + "/" + v + ".bin";
    return from.empty() || !std::ifstream(f).good() ? kernels::path(v) : f;
  };
  l0::Module ma(d.ctx, dir + "/" + gv + ".bin"), mb(d.ctx, bin(gv, o.b_dir));
  l0::Module da(d.ctx, dir + "/" + dv + ".bin"), db(d.ctx, bin(dv, o.b_dir));
  l0::Module qm(d.ctx, kernels::path(gv));
  l0::Kernel qb(qm, "pf_moe_i8_quant");
  qb.group_size(64);
  qb.arg_ptr(0, x.ptr()); qb.arg_ptr(1, xq.ptr()); qb.arg_ptr(2, xs); qb.arg(3, C);
  // the against dir's quant into its own xq/xs, to compare its bytes with this build's (under --same both arms run
  // this build's binary into the same buffer: the identical-binary timing row)
  l0::Mem xqa = d.filled(size_t(C) * (D + G * 4), 0u);
  void* xsa = xqa.as<uint8_t>() + size_t(C) * D;
  l0::Module qma(d.ctx, o.same ? kernels::path(gv) : dir + "/" + gv + ".bin");
  l0::Kernel qa(qma, "pf_moe_i8_quant");
  qa.group_size(64);
  qa.arg_ptr(0, x.ptr());
  qa.arg_ptr(1, o.same ? xq.ptr() : xqa.ptr());
  qa.arg_ptr(2, o.same ? xs : xsa);
  qa.arg(3, C);
  // arm 0 the against dir, arm 1 this build
  struct Arm {
    std::vector<l0::Kernel> gu;   // [0] int8 h, [1] bf16 h
    l0::Kernel dn;
    uint32_t gx, gy, dx, dy;
  };
  std::vector<Arm> arms;
  for (int a = 0; a < 2; ++a) {
    l0::Module& gm = a == 0 ? ma : mb;
    l0::Module& dm = a == 0 ? da : db;
    const I8Geom& g = a == 0 ? ga : gb;
    const uint32_t gwgm = g.gwgm, gwgn = g.gwgn, dwgm = g.dwgm, dwgn = g.dwgn;
    Arm ar{{}, l0::Kernel(dm, "pf_moe_i8_dn"), NG / (32 * gwgn), (n_it + gwgm - 1) / gwgm, D / (32 * dwgn),
           (n_it + dwgm - 1) / dwgm};
    for (uint32_t f = 0; f < 2; ++f) {
      ar.gu.emplace_back(gm, "pf_moe_i8_gu");
      l0::Kernel& k = ar.gu.back();
      ze_kernel_properties_t kp{};
      kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
      zeKernelGetProperties(k.handle(), &kp);
      k.group_size(kp.requiredGroupSizeX);
      k.arg_ptr(0, items.ptr()); k.arg_ptr(1, xq.ptr()); k.arg_ptr(2, xs); k.arg_ptr(3, tg.ptr());
      k.arg_ptr(4, gsh); k.arg_ptr(5, h[a].ptr()); k.arg_ptr(6, hq[a].ptr()); k.arg_ptr(7, hs[a]);
      k.arg_ptr(8, row_tok.ptr()); k.arg(9, f == 0 ? 0u : 2u);   // int8 h, then bf16 h
      k.arg_ptr(10, d.sig());
      k.indirect_host();
    }
    {   // the down's binary's own work-group size (WGR row sub-groups an item where it has them)
      ze_kernel_properties_t kp{};
      kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
      zeKernelGetProperties(ar.dn.handle(), &kp);
      ar.dn.group_size(kp.requiredGroupSizeX);
    }
    ar.dn.arg_ptr(0, items.ptr()); ar.dn.arg_ptr(1, hq[a].ptr()); ar.dn.arg_ptr(2, hs[a]);
    ar.dn.arg_ptr(3, td.ptr()); ar.dn.arg_ptr(4, dsh); ar.dn.arg_ptr(5, yc[a].ptr());
    ar.dn.indirect_host();
    arms.push_back(std::move(ar));
  }
  d.run([&](l0::CmdList& l) { l.launch(qb, (C + 3) / 4); });
  d.run([&](l0::CmdList& l) { l.launch(qa, (C + 3) / 4); });
  const auto cmp = [&](const l0::Mem& x, const l0::Mem& y) {
    const std::vector<uint8_t> p = d.read<uint8_t>(x, x.size()), q = d.read<uint8_t>(y, y.size());
    size_t n = 0;
    for (size_t i = 0; i < p.size(); ++i) n += p[i] != q[i];
    return n;
  };
  // both arms over the item list as the sort writes it, then over the list without its last item (the other
  // parity: a pair whose second item is NONE - the tail of an odd count - reads no table row)
  size_t differ = 0;
  for (int v = 0; v < 2; ++v) {
    if (v == 1) {
      for (int w = 0; w < 4; ++w) it[4 * (n_raw - 1) + w] = pf_moe_ref::kNone;
      d.imm.copy(items.ptr(), it.data(), it.size() * sizeof(uint32_t));
    }
    for (int a = 0; a < 2; ++a)
      for (uint32_t f = 0; f < 2; ++f)
        d.run([&](l0::CmdList& l) {
          l.launch(arms[a].gu[f], arms[a].gx, arms[a].gy);
          if (f == 0) l.launch(arms[a].dn, arms[a].dx, arms[a].dy);
        });
    differ += cmp(hq[0], hq[1]) + cmp(h[0], h[1]) + cmp(yc[0], yc[1]);   // hq and hs (hs at its tail)
  }
  const size_t qdiffer = o.same ? size_t(0) : cmp(xq, xqa);   // xq and xs (xs at its tail): the quant's bytes
  if (o.check) {
    CHECK_EQ(differ, size_t(0));
    CHECK_EQ(qdiffer, size_t(0));
  }
  const Dev::Pair pq = d.time_pair([&](l0::CmdList& l) { l.launch(qa, (C + 3) / 4); },
                                  [&](l0::CmdList& l) { l.launch(qb, (C + 3) / 4); });
  const Dev::Pair pg = d.time_pair([&](l0::CmdList& l) { l.launch(arms[0].gu[0], arms[0].gx, arms[0].gy); },
                                   [&](l0::CmdList& l) { l.launch(arms[1].gu[0], arms[1].gx, arms[1].gy); });
  const Dev::Pair pd = d.time_pair([&](l0::CmdList& l) { l.launch(arms[0].dn, arms[0].dx, arms[0].dy); },
                                   [&](l0::CmdList& l) { l.launch(arms[1].dn, arms[1].dx, arms[1].dy); });
  std::printf("%s%s C %u (%u items): %zu bytes differ (hq+hs, h, down, both parities), %zu (quant xq+xs); quant %.1f -> %.1f us "
              "(%.3fx); gate||up %.1f -> %.1f us (%.3fx), down %.1f -> %.1f us (%.3fx)\n",
              qs.name, tp ? " tp card" : "", C, n_raw, differ, qdiffer, pq.a, pq.b, pq.ratio, pg.a, pg.b, pg.ratio, pd.a,
              pd.b, pd.ratio);
}

int moe_i8_against(Dev& d, const I8Opts& o, const std::vector<uint32_t>& rows, const std::vector<std::string>& shapes) {
  const auto want = [&](const char* n) { return std::find(shapes.begin(), shapes.end(), n) != shapes.end(); };
  for (const bool tp : {false, true})
    for (const uint32_t C : rows) {
      if (want(tp ? "q4m-tp" : "q4m")) moe_i8_against(d, o, moe_ref::e256_shape(), qk::kQwen4Moe, C, tp);
      if (want(tp ? "fn-tp" : "fn")) moe_i8_against(d, o, {kE, kK, kD, qk::kInter, kRn}, qk::kFlashNext, C, tp);
    }
  std::printf("qwen4exp_pf_glue_test --moe-i8-against OK\n");
  return 0;
}

// ---- --tp-aix ---------------------------------------------------------------------------------------------------
// Qwen4-35B-A3B's tp card gate||up at C rows, random top-k routes: q4_pf_gather_routed + the _SHX binary against the
// _AIX one (every row read from x through row_tok, all 512 columns a work-group) - every output word of the routed and
// shared rows, and the time (interleaved pairs after a warm-up round). `tbl` the expert tier's table form, its rows in
// VRAM here.
void tp_aix(Dev& d, moe_ref::Shape sh, const qk::Q4Shapes& qs, uint32_t C, bool tbl) {
  sh.inter = qk::tp_inter(qs);
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I, wgn = qk::kTpPfGuWgN;
  std::mt19937 rng(C);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  const std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  const uint32_t n_it = uint32_t(it.size() / 4), T = pf_moe_ref::tmax(sh, C), rows = st.rows_used();
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok), hdr = d.up(st.hdr);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 43));
  const l0::Mem wgu = d.up(random_blocks(sh.gate_up_words() * (E + 1), 4097));
  std::vector<uint64_t> row(E);
  for (uint32_t e = 0; e < E; ++e)
    row[e] = reinterpret_cast<uint64_t>(wgu.as<uint32_t>() + size_t(e) * sh.gate_up_words());
  const l0::Mem table = d.up(row);
  const void* w = tbl ? table.ptr() : wgu.ptr();
  const void* w_sh = wgu.as<uint32_t>() + size_t(E) * sh.gate_up_words();
  l0::Mem xg = d.filled(size_t(T) * kTm * D * 2, 0u), ha = d.filled(size_t(T) * kTm * I * 2, 0u);
  K gat(d, qk::pf_moe_variant(qs), "q4_pf_gather_routed", 64), shx(d, qk::tp_pf_moe_gu_variant(tbl, qs), "pf_moe_q4gemm", wgn / 2);
  const auto args = [](K& k, std::initializer_list<const void*> a) {
    uint32_t i = 0;
    for (const void* p : a) k.k.arg_ptr(i++, p);
  };
  args(gat, {x.ptr(), hdr.ptr(), row_tok.ptr(), xg.ptr()});
  args(shx, {items.ptr(), xg.ptr(), w, w_sh, ha.ptr(), x.ptr(), hdr.ptr(), d.sig()});
  if (tbl) shx.k.indirect_host();
  const auto old = [&](l0::CmdList& l) {
    l.launch(gat.k, T * kTm);
    l.launch(shx.k, NG / wgn, n_it);
  };
  d.run(old);
  const std::vector<uint16_t> a = d.read<uint16_t>(ha, size_t(rows) * I);
  std::printf("%s tp card C %u (%u items): gather + _SHX against _AIX\n", qs.name, C, n_it);
  const std::string v = qk::tp_pf_moe_gu_aix_variant(tbl, qs);
  l0::Mem hb = d.filled(size_t(T) * kTm * I * 2, 0u);
  K ix(d, v, "pf_moe_q4gemm", qk::tp_pf_moe_gu_aix_cols(qs) / 2);
  args(ix, {items.ptr(), x.ptr(), w, w_sh, hb.ptr(), row_tok.ptr(), d.sig()});
  if (tbl) ix.k.indirect_host();
  const auto nw = [&](l0::CmdList& l) { l.launch(ix.k, NG / qk::tp_pf_moe_gu_aix_cols(qs), n_it); };
  d.run(nw);
  const std::vector<uint16_t> b = d.read<uint16_t>(hb, size_t(rows) * I);
  size_t bad = 0;
  for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
  std::printf("   %s: %zu of %zu words differ from the gathered form; spill %u B\n", v.c_str(), bad, a.size(),
              ix.spill());
  CHECK_EQ(bad, size_t(0));
  time_pair(d, v.c_str(), old, nw);
}

// --tp-combine: a tp card's down + q4_pf_moe_combine_tp against the down over the routed rows only (no W_sh) + the
// shared expert's down with the combine as its epilogue (pf_moe_q4gemm _CMB) - every output word, then each launch
// timed alone and the two pairs against each other.
void tp_combine(Dev& d, moe_ref::Shape sh, const qk::Q4Shapes& qs, uint32_t C) {
  sh.inter = qk::tp_inter(qs);
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, wgn = kernels::pf_moe::kQ4WgN;
  std::mt19937 rng(C + 7);
  std::uniform_real_distribution<float> uw(0.0f, 0.3f);
  std::vector<uint32_t> ids(E), routes(size_t(C) * qk::route::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    uint32_t* r = routes.data() + size_t(t) * qk::route::kWords;
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) {
      r[qk::route::kIds + j] = ids[j];
      const float w = common::bf16_to_f32(common::f32_to_bf16(uw(rng)));
      std::memcpy(&r[qk::route::kWeights + j], &w, 4);
    }
    const float sg = common::bf16_to_f32(common::f32_to_bf16(uw(rng) * 3.0f));
    std::memcpy(&r[qk::route::kSharedGate], &sg, 4);
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  const std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  const uint32_t n_it = uint32_t(it.size() / 4), T = pf_moe_ref::tmax(sh, C), n_sh = (C + kMi - 1) / kMi;
  const l0::Mem items = d.up(it), hdr = d.up(st.hdr), pair_row = d.up(st.pair_row), rt = d.up(routes);
  const l0::Mem h = d.up(random_bf16(size_t(T) * kTm * I, -1.0f, 1.0f, 44));
  const l0::Mem wdn = d.up(random_blocks(sh.down_words() * (E + 1), 4099));
  const void* w_sh = wdn.as<uint32_t>() + size_t(E) * sh.down_words();
  l0::Mem y = d.filled(size_t(T) * kTm * D * 2, 0u), oa = d.filled(size_t(C) * D * 2, 0u),
          ob = d.filled(size_t(C) * D * 2, 0u);
  K dn(d, qk::tp_pf_moe_dn_variant(false, qs), "pf_moe_q4gemm", wgn / 2),
      dr(d, qk::tp_pf_moe_dn_variant(false, qs), "pf_moe_q4gemm", wgn / 2),
      cb(d, qk::tp_pf_combine_variant(qs), "q4_pf_moe_combine_tp", 64),
      cm(d, qk::tp_pf_moe_dn_variant(false, qs) + "_CMB", "pf_moe_q4gemm", wgn / 2);
  const auto args = [](K& k, std::initializer_list<const void*> a) {
    uint32_t i = 0;
    for (const void* p : a) k.k.arg_ptr(i++, p);
  };
  args(dn, {items.ptr(), h.ptr(), wdn.ptr(), w_sh, y.ptr()});
  args(dr, {items.ptr(), h.ptr(), wdn.ptr(), nullptr, y.ptr()});
  args(cb, {rt.ptr(), hdr.ptr(), pair_row.ptr(), y.ptr(), oa.ptr()});
  cb.k.arg(5, C);
  args(cm, {items.ptr(), h.ptr(), wdn.ptr(), w_sh, ob.ptr(), hdr.ptr(), rt.ptr(), pair_row.ptr(), y.ptr()});
  const auto l_dn = [&](l0::CmdList& l) { l.launch(dn.k, D / wgn, n_it); };
  const auto l_dr = [&](l0::CmdList& l) { l.launch(dr.k, D / wgn, n_it); };
  const auto l_cb = [&](l0::CmdList& l) { l.launch(cb.k, D / qk::kPfCombineCols, C); };
  const auto l_cm = [&](l0::CmdList& l) { l.launch(cm.k, D / wgn, n_sh); };
  const auto old = [&](l0::CmdList& l) {
    l_dn(l);
    l_cb(l);
  };
  const auto nw = [&](l0::CmdList& l) {
    l_dr(l);
    l_cm(l);
  };
  d.run(old);
  d.run(nw);
  const std::vector<uint16_t> a = d.read<uint16_t>(oa, size_t(C) * D), b = d.read<uint16_t>(ob, size_t(C) * D);
  size_t bad = 0;
  for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
  std::printf("%s tp card C %u (%u items, %u shared): down + combine_tp against routed down + _CMB: %zu of %zu words "
              "differ; _CMB spill %u B\n",
              qs.name, C, n_it, n_sh, bad, a.size(), cm.spill());
  CHECK_EQ(bad, size_t(0));
  CHECK(std::any_of(a.begin(), a.end(), [](uint16_t v) { return v != 0; }));
  for (int r = 0; r < 2; ++r) {   // the first round a warm-up
    const double t_dn = d.time(l_dn), t_dr = d.time(l_dr), t_cb = d.time(l_cb), t_cm = d.time(l_cm);
    if (r)
      std::printf("  alone: down %.1f us, routed down %.1f, combine_tp %.1f, _CMB %.1f\n", t_dn, t_dr, t_cb, t_cm);
  }
  time_pair(d, "down + combine_tp -> routed down + _CMB", old, nw);
}

// The int8 prompt pass's GDN head ending in the rotation and quantisation (pf_gated_head_had) against the head's bf16
// rows and pf_quant_had over them, as the GDN walk runs them: C rows in calls of w (each call's head, then one quant
// over the C rows; or each call's pf_gated_head_had) at the card's v heads (one card, or a tp card's half), the qkv||z
// partials as bf16 words (_PB) - every int8 word and scale. `timing`: the walk's launches old against new
// (interleaved pairs after a warm-up round).
void had_fold(Dev& d, const qk::Q4Shapes& sh, bool tp, uint32_t C, uint32_t w, bool timing) {
  const uint32_t gk = tp ? sh.gdn_k_heads / 2 : sh.gdn_k_heads, gv = tp ? sh.gdn_v_heads / 2 : sh.gdn_v_heads;
  const uint32_t kw = gv * 128, qkvz_n = (2 * gk + 2 * gv) * 128, nblk = kw / 1024;
  const std::string hv = kernels::pf_gated_head_variant(gk, gv) + (sh.gate_silu ? "_OB" : "_SIG_OB") + "_PB";
  const l0::Mem qkvz = d.up(random_bf16(size_t(C) * qkvz_n, -3.f, 3.f, 700)),
                o = d.up(random_bf16(size_t(C) * kw, -2.f, 2.f, 701)), gw = d.up(random_bf16(128, 0.5f, 1.5f, 702)),
                sgn = d.up(runtime::prefill::int8_signs(kw));
  l0::Mem y = d.filled(size_t(C) * kw * 2, 0u), xa = d.filled(size_t(C) * kw, 0u), sa = d.filled(size_t(C) * 4, 0u),
          xb = d.filled(size_t(C) * kw, 0u), sb = d.filled(size_t(C) * 4, 0u);
  K head(d, hv, "pf_gated_head_sg", 128), quant(d, kernels::pf_quant_had_variant(kw), "pf_quant_had", 16 * nblk),
      had(d, hv, "pf_gated_head_had", 16 * nblk);
  const auto at = [](const l0::Mem& m, size_t off) { return static_cast<const uint8_t*>(m.ptr()) + off; };
  quant.k.arg_ptr(0, y.ptr());
  quant.k.arg_ptr(1, sgn.ptr());
  quant.k.arg_ptr(2, xa.ptr());
  quant.k.arg_ptr(3, sa.ptr());
  quant.k.arg(4, kw);
  const auto old = [&](l0::CmdList& l) {
    for (uint32_t p = 0; p < C; p += w) {
      const uint32_t n = std::min(w, C - p);
      head.k.arg_ptr(0, at(qkvz, size_t(p) * qkvz_n * 2));
      head.k.arg_ptr(1, at(o, size_t(p) * kw * 2));
      head.k.arg_ptr(2, gw.ptr());
      head.k.arg_ptr(3, at(y, size_t(p) * kw * 2));
      head.k.arg(4, n);
      l.launch(head.k, gv / 8, n);
    }
    l.launch(quant.k, C);
  };
  const auto nw = [&](l0::CmdList& l) {
    for (uint32_t p = 0; p < C; p += w) {
      const uint32_t n = std::min(w, C - p);
      had.k.arg_ptr(0, at(qkvz, size_t(p) * qkvz_n * 2));
      had.k.arg_ptr(1, at(o, size_t(p) * kw * 2));
      had.k.arg_ptr(2, gw.ptr());
      had.k.arg_ptr(3, sgn.ptr());
      had.k.arg_ptr(4, at(xb, size_t(p) * kw));
      had.k.arg_ptr(5, at(sb, size_t(p) * 4));
      l.launch(had.k, 1, n);
    }
  };
  d.run(old);
  d.run(nw);
  const std::vector<uint8_t> a = d.read<uint8_t>(xa, size_t(C) * kw), b = d.read<uint8_t>(xb, size_t(C) * kw);
  const std::vector<uint32_t> as = d.read<uint32_t>(sa, C), bs = d.read<uint32_t>(sb, C);
  size_t bad = 0, bad_s = 0;
  for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
  for (uint32_t m = 0; m < C; ++m) bad_s += as[m] != bs[m];
  std::printf("had %s %s C %u in %u-row calls (%s, K %u): %zu of %zu int8 words, %zu of %u scales differ; spill %u B\n",
              sh.name, tp ? "tp card" : "one card", C, w, hv.c_str(), kw, bad, a.size(), bad_s, C, had.spill());
  CHECK_EQ(bad, size_t(0));
  CHECK_EQ(bad_s, size_t(0));
  CHECK(std::any_of(as.begin(), as.end(), [](uint32_t v) { return v != 0; }));
  CHECK_EQ(had.spill(), 0u);
  if (timing)
    time_pair(d, ("head + quant -> head_had " + std::string(sh.name) + (tp ? " tp " : " ") + std::to_string(C) + "/" +
                  std::to_string(w)).c_str(), old, nw);
}

// The int8 prompt pass's attention gate ending in the rotation and quantisation (pf_attn_gate_had, over the int8
// cache pf_attn_gate_kv8_had) against the gate's bf16 rows and pf_quant_had over them: every int8 word and scale of
// C rows at the card's q heads (one card, or a tp card's half). `timing`: the two launches against the one.
void gate_fold(Dev& d, const qk::Q4Shapes& sh, bool tp, bool kv8, uint32_t C, bool timing) {
  const uint32_t qh = tp ? sh.q_heads / 2 : sh.q_heads, kvh = tp ? std::max(1u, sh.kv_heads / 2) : sh.kv_heads;
  const uint32_t kw = qh * 256, qkv_n = (2 * qh + 2 * kvh) * 256, nblk = kw / 1024;
  const std::string base = tp ? qk::tp_pf_gate_variant(sh) : qk::pf_gate_q4_variant(sh);
  const std::string gv = kv8 ? qk::kv8_variant(base) : base;
  std::vector<float> of(size_t(qh) * C * 256), pf(size_t(C) * qkv_n);
  std::mt19937 rng(800);
  std::uniform_real_distribution<float> u(-4.f, 4.f);
  for (float& v : of) v = u(rng);
  for (float& v : pf) v = u(rng);
  const l0::Mem o = d.up(of), part = d.up(pf), sgn = d.up(runtime::prefill::int8_signs(kw));
  l0::Mem y = d.filled(size_t(C) * kw * 2, 0u), xa = d.filled(size_t(C) * kw, 0u), sa = d.filled(size_t(C) * 4, 0u),
          xb = d.filled(size_t(C) * kw, 0u), sb = d.filled(size_t(C) * 4, 0u);
  K gate(d, gv, kv8 ? "pf_attn_gate_kv8" : "pf_attn_gate", kv8 ? kernels::kPfGateWg : 256u),
      quant(d, kernels::pf_quant_had_variant(kw), "pf_quant_had", 16 * nblk),
      had(d, gv, kv8 ? "pf_attn_gate_kv8_had" : "pf_attn_gate_had", 16 * nblk);
  gate.k.arg_ptr(0, o.ptr());
  gate.k.arg_ptr(1, part.ptr());
  gate.k.arg_ptr(2, y.ptr());
  gate.k.arg(3, C * 256);
  quant.k.arg_ptr(0, y.ptr());
  quant.k.arg_ptr(1, sgn.ptr());
  quant.k.arg_ptr(2, xa.ptr());
  quant.k.arg_ptr(3, sa.ptr());
  quant.k.arg(4, kw);
  had.k.arg_ptr(0, o.ptr());
  had.k.arg_ptr(1, part.ptr());
  had.k.arg_ptr(2, sgn.ptr());
  had.k.arg_ptr(3, xb.ptr());
  had.k.arg_ptr(4, sb.ptr());
  had.k.arg(5, C * 256);
  const auto old = [&](l0::CmdList& l) {
    l.launch(gate.k, qh, C);
    l.launch(quant.k, C);
  };
  const auto nw = [&](l0::CmdList& l) { l.launch(had.k, 1, C); };
  d.run(old);
  d.run(nw);
  const std::vector<uint8_t> a = d.read<uint8_t>(xa, size_t(C) * kw), b = d.read<uint8_t>(xb, size_t(C) * kw);
  const std::vector<uint32_t> as = d.read<uint32_t>(sa, C), bs = d.read<uint32_t>(sb, C);
  size_t bad = 0, bad_s = 0;
  for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
  for (uint32_t m = 0; m < C; ++m) bad_s += as[m] != bs[m];
  std::printf("gate %s %s%s C %u (%s, K %u): %zu of %zu int8 words, %zu of %u scales differ; spill %u B\n", sh.name,
              tp ? "tp card" : "one card", kv8 ? " int8 KV" : "", C, gv.c_str(), kw, bad, a.size(), bad_s, C,
              had.spill());
  CHECK_EQ(bad, size_t(0));
  CHECK_EQ(bad_s, size_t(0));
  CHECK(std::any_of(as.begin(), as.end(), [](uint32_t v) { return v != 0; }));
  CHECK_EQ(had.spill(), 0u);
  if (timing)
    time_pair(d, ("gate + quant -> gate_had " + std::string(sh.name) + (tp ? " tp" : "") + (kv8 ? " kv8 " : " ") +
                  std::to_string(C)).c_str(), old, nw);
}
}  // namespace

int main(int argc, char** argv) {
  const bool timing = argc > 1 && std::string(argv[1]) == "--time";
  if (l0::Context::gpu_count() < 1) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  Dev d;
  if (argc > 1 && std::string(argv[1]) == "--q4m") {
    for (const bool even : {false, true}) {
      q4m(d, moe_ref::e256_shape(), kernels::pf_moe::kQ4AixWgN / 2, even);
      q4m(d, {kE, kK, kD, qk::kInter, kRn}, kernels::pf_moe::kQ4WgN / 2, even);
    }
    std::printf("qwen4exp_pf_glue_test --q4m OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--tp-aix") {
    for (const uint32_t C : {2048u, 4096u, 8192u})
      for (const bool tbl : {false, true}) tp_aix(d, moe_ref::e256_shape(), qk::kQwen4Moe, C, tbl);
    std::printf("qwen4exp_pf_glue_test --tp-aix OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--tp-combine") {
    for (const uint32_t C : {8u, 37u, 124u, 256u, 512u, 1024u, 2048u, 4096u, 8192u}) {
      tp_combine(d, moe_ref::e256_shape(), qk::kQwen4Moe, C);
      tp_combine(d, {kE, kK, kD, qk::kInter, kRn}, qk::kFlashNext, C);
    }
    std::printf("qwen4exp_pf_glue_test --tp-combine OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--had") {
    const bool t = argc > 2 && std::string(argv[2]) == "--time";
    // the chunks the walks run (one card 4096; tp 2048 at a 4096-row prompt, 8192 past it) in their GDN calls
    for (const qk::Q4Shapes* sh : {&qk::kQwen4Moe, &qk::kFlashNext})
      for (const bool tp : {false, true}) {
        const uint32_t v = tp ? sh->gdn_v_heads / 2 : sh->gdn_v_heads;
        const uint32_t w = v == 48 ? 256 : v == 32 ? 512 : v == 16 ? 1024 : 8192;
        for (const uint32_t C : tp ? std::vector<uint32_t>{2048u, 8192u} : std::vector<uint32_t>{4096u})
          had_fold(d, *sh, tp, C, std::min(w, C), t);
      }
    for (const qk::Q4Shapes* sh : {&qk::kQwen4Moe, &qk::kFlashNext})
      for (const bool tp : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t C : tp ? std::vector<uint32_t>{2048u, 8192u} : std::vector<uint32_t>{4096u})
            gate_fold(d, *sh, tp, kv8, C, t);
    std::printf("qwen4exp_pf_glue_test --had OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--moe-i8") {
    for (const bool tp : {false, true})
      for (const uint32_t C : {512u, 1024u, 2048u, 4096u, 8192u}) {
        moe_i8(d, moe_ref::e256_shape(), qk::kQwen4Moe, C, tp);
        moe_i8(d, {kE, kK, kD, qk::kInter, kRn}, qk::kFlashNext, C, tp);
      }
    std::printf("qwen4exp_pf_glue_test --moe-i8 OK\n");
    return 0;
  }
  if (argc > 2 && std::string(argv[1]) == "--glue-against") {
    GlueOpts o;
    o.a_dir = argv[2];
    std::vector<uint32_t> rows = {2048, 4096, 8192};
    std::vector<std::string> shapes = {"q4m", "fn"};
    for (int i = 3; i + 1 < argc; i += 2) {
      const std::string k = argv[i], v = argv[i + 1];
      if (k == "--rows") {
        rows.clear();
        for (const std::string& r : split_csv(v)) rows.push_back(uint32_t(std::stoul(r)));
      } else if (k == "--shapes") shapes = split_csv(v);
      else if (k == "--same") o.same = v != "0";
    }
    return glue_against(d, o, rows, shapes);
  }
  if (argc > 2 && std::string(argv[1]) == "--moe-i8-against") {
    const auto split = [](const std::string& v, char c = ',') { return split_csv(v, c); };
    const auto geom = [&](const std::string& v) {   // "1x20x1x8": gate||up WGM x WGN, down WGM x WGN
      const std::vector<std::string> p = split(v, 'x');
      return I8Geom{uint32_t(std::stoul(p[0])), uint32_t(std::stoul(p[1])), uint32_t(std::stoul(p[2])),
                    uint32_t(std::stoul(p[3]))};
    };
    I8Opts o;
    o.a_dir = argv[2];
    std::vector<uint32_t> rows = {2048, 4096, 8192};
    std::vector<std::string> shapes = {"q4m", "fn", "q4m-tp", "fn-tp"};
    for (int i = 3; i + 1 < argc; i += 2) {
      const std::string k = argv[i], v = argv[i + 1];
      if (k == "--rows") {
        rows.clear();
        for (const std::string& r : split(v)) rows.push_back(uint32_t(std::stoul(r)));
      } else if (k == "--shapes") shapes = split(v);
      else if (k == "--b-dir") o.b_dir = v;
      else if (k == "--a-geom") o.a_geom = geom(v), o.a_geom_set = true;
      else if (k == "--b-geom") o.b_geom = geom(v), o.b_geom_set = true;
      else if (k == "--check") o.check = v != "0";
      else if (k == "--same") o.same = v != "0";
    }
    return moe_i8_against(d, o, rows, shapes);
  }
  const std::vector<uint32_t> routes = route(d, timing);
  const l0::Mem rt = d.up(routes), x = d.up(random_bf16(size_t(kC) * kD, -0.5f, 0.5f, 600));
  const Sorted s = sort(d, rt, kC);
  gather_gate_up(d, s, x, timing);
  if (timing) gate_up_wide(d, routes, d.read<uint16_t>(x, size_t(kC) * kD));
  combines(d, rt, s, timing);
  downs(d, s, timing);
  std::printf("qwen4exp_pf_glue_test OK\n");
  return 0;
}
