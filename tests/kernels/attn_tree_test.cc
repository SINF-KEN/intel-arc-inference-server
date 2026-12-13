// The draft-tree builds of the 16-row list's full attention (src/kernels/tree_desc.h): attn_prep_M16_TREE (RoPE at
// pos + the row's depth, K / V at slot pos + m) and attn_verify_dpas_M16_T8_TREE (a row's list keys its ancestors and
// itself) with its reduce attn_v2_M16_T8_TREE, against the one form's 16-row binaries (the 8-row line in two row
// chunks of 8 at 8 key blocks, attn_verify_dpas_M16_T8 and attn_v2_M16_T8).
//   1. chain: a chain's tree gives every partial and output word of the production attention, and every q, gate, K
//      and V word of the production attn_prep, at 0 .. 32k keys and 16 / 15 active rows;
//   2. siblings: a row's partials and output are bit for bit the same when every list slot off its ancestors holds other
//      K / V and the rest of the tree changes (random trees of 15 at 4k and 32k, the row's path kept);
//   3. prep: row m of attn_prep's TREE build at depth d is the production row m at position pos + d - m (its K / V at
//      slot pos + m), bit for bit;
//   4. path: row i of a tree against the production row at its depth d over the chain of its path (the ancestors' K / V
//      at pos .. pos + d): every partial and output word bit for bit.
//   attn_tree_test [--bench]   --bench: the production and TREE attention (with its attn_verify_tree_pv; a chain, a
//                              random tree of 15) at 16 rows, 512, 4k and 32k keys, us a launch.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <level_zero/ze_api.h>

#include "check.h"
#include "common/bf16.h"
#include "kernels/kernels.h"
#include "prefill/pf_harness.h"
#include "runtime/control.h"

namespace {
constexpr uint32_t M = 16, kCapacity = 33000, kKvRow = 1024, kRow = 6144, kHeads = 24, kBlocks = 8, kHd = 256, kChunks = 2;
constexpr size_t kPart = size_t(kHeads) * kBlocks * M * 258;

// parent[r] for r = 1..15 (row 0 the anchor): the tree's depth and ancestor masks into `t`, a chain where parent is empty
void set_tree(runtime::Control* c, const std::vector<uint8_t>& parent) {
  runtime::TreeDesc& t = c->tree;
  std::memset(&t, 0, sizeof t);
  t.rows = M;
  t.anc[0] = 1;
  for (uint32_t r = 1; r < M; ++r) {
    const uint32_t p = parent.empty() ? r - 1 : parent[r];
    t.parent[r] = uint8_t(p);
    t.depth[r] = uint8_t(t.depth[p] + 1);
    t.anc[r] = uint16_t(t.anc[p] | (1u << r));
  }
}
std::vector<uint8_t> random_tree(std::mt19937& g) {
  std::vector<uint8_t> parent(M, 0);
  for (uint32_t r = 1; r < M; ++r) parent[r] = uint8_t(g() % r);
  return parent;
}
uint32_t ulps(uint16_t a, uint16_t b) {
  const auto key = [](uint16_t h) { return (h & 0x8000u) ? int32_t(0x8000u) - int32_t(h & 0x7FFFu) : int32_t(0x8000u + h); };
  return uint32_t(std::abs(key(a) - key(b)));
}

struct Attn {
  l0::Module module, red_module;
  l0::Kernel dec, reduce;
  l0::Mem partial, out, tfix;
  l0::CmdList list;
  std::unique_ptr<l0::Kernel> pv;   // the TREE build's second entry: the rows off the top-1 chain
  Attn(pf_harness::Dev& d, bool tree, l0::Mem& control, l0::Mem& q, l0::Mem& gate, l0::Mem& k, l0::Mem& v)
      : module(d.ctx, kernels::path(tree ? kernels::attn_verify_dpas_tree_variant()
                                         : kernels::attn_verify_dpas_variant(M, kBlocks, false))),
        red_module(d.ctx, kernels::path(tree ? kernels::attn_v2_tree_variant() : kernels::attn_v2_variant(M, kBlocks))),
        dec(module.kernel("attn_verify_dpas")), reduce(red_module.kernel("attn_reduce_v2")),
        partial(d.ctx, l0::MemKind::Device, (kPart + 16) * 4),
        out(d.ctx, l0::MemKind::Device, (size_t(M) * kRow + 16) * 2),
        tfix(d.ctx, l0::MemKind::Device, kernels::attn_tree_fix_bytes()), list(l0::CmdList::regular(d.ctx)) {
    ze_kernel_properties_t p{};
    p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    CHECK(zeKernelGetProperties(dec.handle(), &p) == ZE_RESULT_SUCCESS && p.requiredGroupSizeX >= 16);
    dec.group_size(p.requiredGroupSizeX);
    reduce.group_size(256);
    dec.arg_ptr(0, control.ptr()); dec.arg_ptr(1, q.ptr()); dec.arg_ptr(2, k.ptr()); dec.arg_ptr(3, v.ptr());
    dec.arg_ptr(4, partial.ptr());
    reduce.arg_ptr(0, control.ptr()); reduce.arg_ptr(1, partial.ptr());
    reduce.arg_ptr(2, gate.ptr()); reduce.arg_ptr(3, out.ptr());
    if (tree) dec.arg_ptr(5, tfix.ptr());
    list.launch(dec, kChunks, 4, kBlocks);
    if (tree) {
      pv = std::make_unique<l0::Kernel>(module.kernel("attn_verify_tree_pv"));
      pv->group_size(256);
      pv->arg_ptr(0, control.ptr()); pv->arg_ptr(1, v.ptr()); pv->arg_ptr(2, tfix.ptr()); pv->arg_ptr(3, partial.ptr());
      list.launch(*pv, 2 * M, kHeads);
    }
    list.launch(reduce, kHeads, M);
    list.close();
  }
  void run(pf_harness::Dev& d) {
    d.imm.fill(partial.ptr(), 0x7FAFF00Du, partial.size());
    d.imm.fill(out.ptr(), 0xA55AA55Au, out.size());
    d.q.execute(list, &d.fence);
    d.fence.wait();
  }
  std::vector<uint32_t> partials(pf_harness::Dev& d) {
    std::vector<uint32_t> h(partial.size() / 4);
    d.imm.copy(h.data(), partial.ptr(), partial.size());
    return h;
  }
  std::vector<uint16_t> outs(pf_harness::Dev& d) {
    std::vector<uint16_t> h(out.size() / 2);
    d.imm.copy(h.data(), out.ptr(), out.size());
    return h;
  }
};
// row m's partial words: [head][block][m][258]
bool same_row_partials(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, uint32_t m) {
  for (uint32_t h = 0; h < kHeads * kBlocks; ++h)
    if (std::memcmp(&a[(size_t(h) * M + m) * 258], &b[(size_t(h) * M + m) * 258], 258 * 4) != 0) return false;
  return true;
}

// the attention launch (and the TREE build's attn_verify_tree_pv after it), us a launch
double time_us(pf_harness::Dev& d, Attn& a, uint32_t reps) {
  l0::CmdList list = l0::CmdList::regular(d.ctx);
  for (uint32_t i = 0; i < reps; ++i) {
    list.launch(a.dec, kChunks, 4, kBlocks);
    if (a.pv) list.launch(*a.pv, 2 * M, kHeads);
  }
  list.close();
  d.q.execute(list, &d.fence);
  d.fence.wait();
  const auto t0 = std::chrono::steady_clock::now();
  d.q.execute(list, &d.fence);
  d.fence.wait();
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}
}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
  pf_harness::Dev d;
  l0::Mem k(d.ctx, l0::MemKind::Device, size_t(kCapacity) * kKvRow * 2), v(d.ctx, l0::MemKind::Device, k.size());
  l0::Mem q(d.ctx, l0::MemKind::Device, size_t(M) * kRow * 4), gate(d.ctx, l0::MemKind::Device, q.size());
  l0::Mem q2(d.ctx, l0::MemKind::Device, q.size()), gate2(d.ctx, l0::MemKind::Device, q.size());
  l0::Mem control(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
  auto* c = control.as<runtime::Control>();
  {
    std::vector<uint16_t> h(k.size() / 2);
    for (size_t i = 0; i < h.size(); ++i)
      h[i] = uint16_t(((i * 2654435761u) >> 7 & 0x807Fu) | (0x3E00u + ((i * 40503u) >> 5) % 8 * 0x80u));
    d.imm.copy(k.ptr(), h.data(), k.size());
    for (size_t i = 0; i < h.size(); ++i)
      h[i] = uint16_t(((i * 2246822519u) >> 9 & 0x807Fu) | (0x3E00u + ((i * 31337u) >> 4) % 8 * 0x80u));
    d.imm.copy(v.ptr(), h.data(), v.size());
  }
  const auto qh = pf_harness::random_f32(size_t(M) * kRow, 301, 0.0f, 0.03f);
  const auto gh = pf_harness::random_f32(size_t(M) * kRow, 302, 0.0f, 1.0f);
  d.imm.copy(q.ptr(), qh.data(), q.size());
  d.imm.copy(gate.ptr(), gh.data(), gate.size());
  Attn prod(d, false, control, q, gate, k, v), tree(d, true, control, q, gate, k, v);
  Attn chain2(d, false, control, q2, gate2, k, v);   // the path check's production run over its own q / gate

  if (bench) {
    for (uint32_t pos : {512u - M, 4096u - M, 32768u - M}) {
      *c = runtime::Control{};
      c->pos = pos;
      c->n_active = M;
      set_tree(c, {});
      std::mt19937 tg(7);
      const std::vector<uint8_t> branchy = random_tree(tg);
      double a = 1e30, b = 1e30, bt = 1e30;
      for (int r = 0; r < 5; ++r) {   // interleaved, the best of each
        a = std::min(a, time_us(d, prod, 200));
        set_tree(c, {});
        b = std::min(b, time_us(d, tree, 200));
        set_tree(c, branchy);
        bt = std::min(bt, time_us(d, tree, 200));
      }
      std::printf("bench keys=%u attn_verify_dpas M16 T8 %.2f us, TREE chain %.2f us (%.3fx), a random tree of 15 %.2f us "
                  "(%.3fx)\n", pos + M, a, b, b / a, bt, bt / a);
    }
    return 0;
  }

  // 1. chain
  size_t cases = 0;
  for (uint32_t pos : {0u, 1u, 31u, 2047u, 4080u, 4096u, 11585u, 32752u}) {
    for (uint32_t active : {M, M - 1}) {
      *c = runtime::Control{};
      c->pos = pos;
      c->n_active = active;
      set_tree(c, {});
      prod.run(d);
      tree.run(d);
      CHECK(prod.partials(d) == tree.partials(d));
      CHECK(prod.outs(d) == tree.outs(d));
      ++cases;
    }
  }
  std::printf("chain: %zu cases bitwise\n", cases);

  // 2. siblings and 4. path
  std::mt19937 g(53);
  std::vector<uint16_t> save_k(size_t(M) * kKvRow), save_v(save_k.size()), noise(save_k.size());
  uint32_t path_rows = 0, path_same = 0, path_worst = 0, path_part_same = 0;
  size_t path_words = 0, path_eq_words = 0;
  for (uint32_t pos : {4096u - M, 32768u - M}) {
    for (int t = 0; t < 4; ++t) {
      const std::vector<uint8_t> parent = random_tree(g);
      *c = runtime::Control{};
      c->pos = pos;
      c->n_active = M;
      set_tree(c, parent);
      const runtime::TreeDesc base = c->tree;
      tree.run(d);
      const std::vector<uint32_t> p0 = tree.partials(d);
      const std::vector<uint16_t> o0 = tree.outs(d);
      d.imm.copy(save_k.data(), static_cast<uint16_t*>(k.ptr()) + size_t(pos) * kKvRow, save_k.size() * 2);
      d.imm.copy(save_v.data(), static_cast<uint16_t*>(v.ptr()) + size_t(pos) * kKvRow, save_v.size() * 2);
      for (uint32_t i = 0; i < M; ++i) {
        // the list slots off row i's ancestors get other K / V, the other rows another tree's masks
        std::vector<uint16_t> kk = save_k, vv = save_v;
        for (uint32_t j = 0; j < M; ++j)
          if (!((base.anc[i] >> j) & 1u))
            for (uint32_t e = 0; e < kKvRow; ++e) {
              kk[size_t(j) * kKvRow + e] = uint16_t(0x3E00u + g() % 0x400u) ^ uint16_t((g() & 1u) << 15);
              vv[size_t(j) * kKvRow + e] = uint16_t(0x3E00u + g() % 0x400u) ^ uint16_t((g() & 1u) << 15);
            }
        d.imm.copy(static_cast<uint16_t*>(k.ptr()) + size_t(pos) * kKvRow, kk.data(), kk.size() * 2);
        d.imm.copy(static_cast<uint16_t*>(v.ptr()) + size_t(pos) * kKvRow, vv.data(), vv.size() * 2);
        std::vector<uint8_t> other = random_tree(g);
        for (uint32_t r = i; r != 0; r = parent[r]) other[r] = parent[r];
        set_tree(c, other);
        tree.run(d);
        CHECK(same_row_partials(p0, tree.partials(d), i));
        const std::vector<uint16_t> o1 = tree.outs(d);
        CHECK(std::memcmp(&o0[size_t(i) * kRow], &o1[size_t(i) * kRow], kRow * 2) == 0);
        ++cases;
        // 4. the chain of row i's path at depth dd: ancestor at depth t into slot pos + t, q / gate row i into row dd
        std::vector<uint32_t> anc;
        for (uint32_t r = i;; r = base.parent[r]) {
          anc.push_back(r);
          if (r == 0) break;
        }
        std::reverse(anc.begin(), anc.end());
        const uint32_t dd = uint32_t(anc.size()) - 1;
        kk = save_k;
        vv = save_v;
        for (uint32_t t = 0; t <= dd; ++t) {
          std::memcpy(&kk[size_t(t) * kKvRow], &save_k[size_t(anc[t]) * kKvRow], kKvRow * 2);
          std::memcpy(&vv[size_t(t) * kKvRow], &save_v[size_t(anc[t]) * kKvRow], kKvRow * 2);
        }
        d.imm.copy(static_cast<uint16_t*>(k.ptr()) + size_t(pos) * kKvRow, kk.data(), kk.size() * 2);
        d.imm.copy(static_cast<uint16_t*>(v.ptr()) + size_t(pos) * kKvRow, vv.data(), vv.size() * 2);
        std::vector<float> q2h = qh, g2h = gh;
        std::memcpy(&q2h[size_t(dd) * kRow], &qh[size_t(i) * kRow], kRow * 4);
        std::memcpy(&g2h[size_t(dd) * kRow], &gh[size_t(i) * kRow], kRow * 4);
        d.imm.copy(q2.ptr(), q2h.data(), q2.size());
        d.imm.copy(gate2.ptr(), g2h.data(), gate2.size());
        chain2.run(d);
        const std::vector<uint16_t> oc = chain2.outs(d);
        {   // the fp32 partials too: row i's against the chain's row dd, word for word
          const std::vector<uint32_t> pc = chain2.partials(d);
          bool same = true;
          for (uint32_t h = 0; h < kHeads * kBlocks && same; ++h)
            same = std::memcmp(&p0[(size_t(h) * M + i) * 258], &pc[(size_t(h) * M + dd) * 258], 258 * 4) == 0;
          path_part_same += same;
          CHECK(same);
        }
        uint32_t worst = 0;
        size_t eq = 0;
        for (uint32_t e = 0; e < kRow; ++e) {
          const uint32_t u = ulps(o0[size_t(i) * kRow + e], oc[size_t(dd) * kRow + e]);
          worst = std::max(worst, u);
          eq += u == 0;
        }
        path_worst = std::max(path_worst, worst);
        path_words += kRow;
        path_eq_words += eq;
        path_same += worst == 0;
        ++path_rows;
        CHECK(worst == 0);
        d.imm.copy(static_cast<uint16_t*>(k.ptr()) + size_t(pos) * kKvRow, save_k.data(), save_k.size() * 2);
        d.imm.copy(static_cast<uint16_t*>(v.ptr()) + size_t(pos) * kKvRow, save_v.data(), save_v.size() * 2);
      }
    }
  }
  std::printf("siblings: %zu rows bitwise\n", size_t(path_rows));
  std::printf("path: %u rows, %u bitwise the chain of their path (%u with every fp32 partial word), %.4f %% of output "
              "words equal, worst %u bf16 ulp\n",
              path_rows, path_same, path_part_same, 100.0 * double(path_eq_words) / double(path_words), path_worst);

  // 3. prep
  {
    constexpr uint32_t kQkvN = 14336, kS = 2, kRot = 64;
    l0::Module pm(d.ctx, kernels::path(kernels::attn_prep_variant(M))), tm(d.ctx, kernels::path(kernels::attn_prep_tree_variant()));
    l0::Kernel pk = pm.kernel("attn_prep"), tk = tm.kernel("attn_prep");
    const auto part = pf_harness::random_f32(size_t(kS) * M * kQkvN, 401, 0.0f, 1.0f);
    const auto small = pf_harness::random_f32(512, 402, 0.0f, 0.2f);
    std::vector<float> rope(size_t(kCapacity) * kRot);
    for (uint32_t p = 0; p < kCapacity; ++p)
      for (uint32_t i = 0; i < 32; ++i) {
        const double a = p / std::pow(10000000.0, i / 32.0);
        rope[size_t(p) * kRot + i] = float(std::cos(a));
        rope[size_t(p) * kRot + 32 + i] = float(std::sin(a));
      }
    l0::Mem dpart = pf_harness::upload(d.ctx, d.imm, part), dsmall = pf_harness::upload(d.ctx, d.imm, small),
            drope = pf_harness::upload(d.ctx, d.imm, rope);
    const size_t qb = size_t(M) * kHeads * kHd * 4;
    l0::Mem aq(d.ctx, l0::MemKind::Device, qb), ag(d.ctx, l0::MemKind::Device, qb), tq(d.ctx, l0::MemKind::Device, qb),
        tg(d.ctx, l0::MemKind::Device, qb);
    l0::Mem pk_k(d.ctx, l0::MemKind::Device, k.size()), pk_v(d.ctx, l0::MemKind::Device, k.size()),
        tk_k(d.ctx, l0::MemKind::Device, k.size()), tk_v(d.ctx, l0::MemKind::Device, k.size());
    l0::Mem pctl(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
    auto* pc = pctl.as<runtime::Control>();
    const auto bind = [&](l0::Kernel& kn, l0::Mem& ctl, l0::Mem& oq, l0::Mem& og, l0::Mem& ok, l0::Mem& ov) {
      kn.group_size(256);
      kn.arg_ptr(0, ctl.ptr()); kn.arg_ptr(1, dpart.ptr()); kn.arg_ptr(2, dsmall.ptr()); kn.arg_ptr(3, drope.ptr());
      kn.arg_ptr(4, oq.ptr()); kn.arg_ptr(5, og.ptr()); kn.arg_ptr(6, ok.ptr()); kn.arg_ptr(7, ov.ptr());
    };
    bind(pk, pctl, aq, ag, pk_k, pk_v);
    bind(tk, control, tq, tg, tk_k, tk_v);
    const auto rd = [&](l0::Mem& m, size_t off, size_t n) {
      std::vector<uint8_t> h(n);
      d.imm.copy(h.data(), static_cast<const uint8_t*>(m.ptr()) + off, n);
      return h;
    };
    const size_t qrow = size_t(kHeads) * kHd * 4, kvrow = size_t(kKvRow) * 2;
    for (uint32_t pos : {16u, 4080u, 32752u})
      for (int t = 0; t < 3; ++t) {
        *c = runtime::Control{};
        c->pos = pos;
        c->n_active = M;
        set_tree(c, t == 0 ? std::vector<uint8_t>{} : random_tree(g));
        d.run(tk, 28, M);
        for (uint32_t m = 0; m < M; ++m) {
          if (t == 0 && m > 0) break;   // the chain's: one production run at pos covers every row
          const uint32_t dep = c->tree.depth[m];
          *pc = runtime::Control{};
          pc->pos = t == 0 ? pos : pos + dep - m;
          pc->n_active = M;
          d.run(pk, 28, M);
          for (uint32_t r = t == 0 ? 0 : m; r < (t == 0 ? M : m + 1); ++r) {
            const uint32_t rd_dep = c->tree.depth[r];
            CHECK(rd(aq, r * qrow, qrow) == rd(tq, r * qrow, qrow));
            CHECK(rd(ag, r * qrow, qrow) == rd(tg, r * qrow, qrow));
            const size_t ps = size_t(pc->pos + r) * kvrow, ts = size_t(pos + r) * kvrow;
            CHECK(pc->pos + r == pos + rd_dep);
            CHECK(rd(pk_k, ps, kvrow) == rd(tk_k, ts, kvrow));
            CHECK(rd(pk_v, ps, kvrow) == rd(tk_v, ts, kvrow));
            ++cases;
          }
        }
      }
  }
  std::printf("attn_tree_test: %zu cases PASS\n", cases);
  return 0;
}
