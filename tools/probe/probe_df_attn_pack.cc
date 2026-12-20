// probe_df_attn_pack - the batched draft's attention with the blocks packed into 8-row DPAS blocks (several blocks in
// one, a block's first row anywhere inside it): each block's rows against the same block alone at rows 0.. of the
// shape's smallest SEQS list, bitwise.
//
//   probe_df_attn_pack
//
// No checkpoint: random bf16 rings (one layer, 2048 positions, a ring a block), random fp32 q / block K / V. Per shape
// and list (the drafters' SEQS part + reduce: Qwen3.8 one card Q32KV8 at 16 and 32 rows; a Qwen3.8 tp half Q16KV4 at
// 16 and 32; Qwen4-35B-A3B Q16KV2 at 16, 32, 32 over eight blocks and 64), mixes of K packed by runtime::dflash::
// pack_rows and filled by fill_seqs_table as the drafters do; the reference is each block alone at rows 0.. of the
// shape's M 8 list (the tp half has none: its 32-row list, whose block at row 0 is the form before packing). Exits 1
// on any difference.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "runtime/dflash/dflash_rows.h"

namespace {

namespace rd = runtime::dflash;
constexpr uint32_t kHD = 128, kRing = 2048, kPB = 64, kTGT = kRing / kPB, kPart = kHD + 2;

uint16_t to_bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float bf(uint16_t h) {
  const uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
void upload(l0::Context& ctx, void* dev, const void* host, size_t bytes) {
  l0::CmdList c = l0::CmdList::immediate(ctx);
  c.copy(dev, host, bytes);
}
void download(l0::Context& ctx, void* host, const void* dev, size_t bytes) {
  l0::CmdList c = l0::CmdList::immediate(ctx);
  c.copy(host, dev, bytes);
}

struct Shape {
  const char* name;
  uint32_t nh, nkv;
  const char* reduce;   // the reduce's suffix (Qwen4-35B-A3B's is causal)
};
struct List {
  uint32_t M, seqs;
  const char* part_suffix;
};

}  // namespace

int main() {
  l0::Context ctx(0);
  l0::Queue queue(ctx);
  l0::Fence fence(queue);
  std::printf("# device: %s\n", ctx.name().c_str());
  std::mt19937 rng(4321);
  std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
  bool all_ok = true;

  // one SEQS pass at M rows over `blocks` (block z's ring rings[z]): the attention out [M][NH][HD] bf16
  auto pass = [&](const Shape& s, const List& l, const std::vector<rd::SeqsBlock>& blocks,
                  const std::vector<float>& q, const std::vector<float>& kb, const std::vector<float>& vb,
                  const std::vector<const l0::Mem*>& rk, const std::vector<const l0::Mem*>& rv) {
    const std::string base = "df_attn_M" + std::to_string(l.M) + "_Q" + std::to_string(s.nh) + "KV" +
                             std::to_string(s.nkv) + "_D128_R2048_W2048_P64";
    l0::Module mp(ctx, kernels::path(base + "_dpas_g256_" + l.part_suffix));
    l0::Module mr(ctx, kernels::path(base + "_H1_B4" + s.reduce + "_SEQS"));
    const size_t qn = size_t(l.M) * s.nh * kHD, kn = size_t(l.M) * s.nkv * kHD;
    // q: the fp32 rows, then df_qkv_prep's split [M / 8][NH][HD / 16][3][8][16] (bf16 hi, mid, lo)
    std::vector<uint16_t> split(qn * 3);
    for (uint32_t r = 0; r < l.M; ++r)
      for (uint32_t h = 0; h < s.nh; ++h)
        for (uint32_t d = 0; d < kHD; ++d) {
          const float x = q[(size_t(r) * s.nh + h) * kHD + d];
          const uint16_t hi = to_bf(x);
          const float r1 = x - bf(hi);
          const uint16_t mid = to_bf(r1);
          const size_t at = (((size_t(r / 8) * s.nh + h) * (kHD / 16) + d / 16) * 3 * 8 + r % 8) * 16 + d % 16;
          split[at] = hi;
          split[at + 8 * 16] = mid;
          split[at + 2 * 8 * 16] = to_bf(r1 - bf(mid));
        }
    l0::Mem qd(ctx, l0::MemKind::Device, qn * 10), kd(ctx, l0::MemKind::Device, kn * 4),
        vd(ctx, l0::MemKind::Device, kn * 4);
    upload(ctx, qd.ptr(), q.data(), qn * 4);
    upload(ctx, static_cast<uint8_t*>(qd.ptr()) + qn * 4, split.data(), qn * 6);
    upload(ctx, kd.ptr(), kb.data(), kn * 4);
    upload(ctx, vd.ptr(), vb.data(), kn * 4);
    std::vector<uint32_t> t(rd::seqs_table_words(l.M, l.seqs));
    rd::fill_seqs_table(t.data(), l.M, l.seqs, blocks);
    l0::Mem tab(ctx, l0::MemKind::Device, t.size() * 4);
    upload(ctx, tab.ptr(), t.data(), t.size() * 4);
    l0::Mem part(ctx, l0::MemKind::Device, size_t(s.nh) * kTGT * l.M * kPart * 4);
    l0::Mem out(ctx, l0::MemKind::Device, size_t(l.M) * s.nh * kHD * 2);
    const float scale = 1.0f / std::sqrt(float(kHD));
    l0::Kernel p = mp.kernel("df_attn_part");
    p.group_size(16 * (s.nh / s.nkv));
    p.arg_ptr(0, tab.ptr());
    p.arg_ptr(1, qd.ptr());
    for (uint32_t z = 0; z < l.seqs; ++z) {
      p.arg_ptr(2 + z, rk[z < rk.size() ? z : 0]->ptr());
      p.arg_ptr(2 + l.seqs + z, rv[z < rv.size() ? z : 0]->ptr());
    }
    p.arg(2 + 2 * l.seqs, scale);
    p.arg_ptr(3 + 2 * l.seqs, part.ptr());
    l0::Kernel r = mr.kernel("df_attn_reduce");
    r.group_size(kHD);
    r.arg_ptr(0, tab.ptr());
    r.arg_ptr(1, part.ptr());
    r.arg_ptr(2, qd.ptr());
    r.arg_ptr(3, kd.ptr());
    r.arg_ptr(4, vd.ptr());
    r.arg(5, scale);
    r.arg_ptr(6, out.ptr());
    l0::CmdList list = l0::CmdList::regular(ctx);
    list.launch(p, s.nkv, kTGT, l.seqs);   // the list runs its launches in order
    list.launch(r, s.nh, l.M);
    list.close();
    queue.execute(list, &fence);
    fence.wait();
    std::vector<uint16_t> o(size_t(l.M) * s.nh * kHD);
    download(ctx, o.data(), out.ptr(), o.size() * 2);
    return o;
  };

  const Shape q38{"Qwen3.8 one card", 32, 8, ""}, tp{"Qwen3.8 tp half", 16, 4, ""}, q4{"Qwen4-35B-A3B", 16, 2, "_C"};
  struct Case {
    Shape s;
    List l, ref;
    std::vector<std::vector<uint32_t>> mixes;   // each block's rows (K + 1)
  };
  const std::vector<std::vector<uint32_t>> four16 = {{4, 4, 4, 4}, {3, 5, 2, 6}, {1, 7, 8}, {2, 2, 2, 2}, {5, 3}};
  const std::vector<std::vector<uint32_t>> four32 = {{5, 5, 5, 5}, {8, 3, 6, 4}, {7, 2, 5, 1}};
  const std::vector<std::vector<uint32_t>> eight32 = {{4, 4, 4, 4, 4, 4, 4, 4}, {3, 5, 2, 6, 1, 7, 4, 4},
                                                      {8, 2, 2, 2, 6, 3, 5, 1}};
  const std::vector<std::vector<uint32_t>> eight64 = {{8, 3, 6, 4, 7, 2, 5, 1}};
  const std::vector<Case> cases = {
      {q38, {16, 4, "SEQS"}, {8, 4, "SEQS"}, four16},     {q38, {32, 4, "SEQS"}, {8, 4, "SEQS"}, four32},
      {tp, {16, 4, "SEQS"}, {32, 4, "SEQS"}, four16},     {tp, {32, 4, "SEQS"}, {32, 4, "SEQS"}, four32},
      {q4, {16, 4, "SEQS"}, {8, 4, "SEQS"}, four16},      {q4, {32, 4, "SEQS"}, {8, 4, "SEQS"}, four32},
      {q4, {32, 8, "SEQS8"}, {8, 4, "SEQS"}, eight32},    {q4, {64, 8, "SEQS"}, {8, 4, "SEQS"}, eight64},
  };
  for (const Case& c : cases) {
    const std::vector<rd::SeqsList> lists = {{c.l.M, c.l.seqs}};
    for (const std::vector<uint32_t>& need : c.mixes) {
      const rd::RowsPack pk = rd::pack_rows(need, lists);
      if (pk.rows != c.l.M) {
        std::printf("%s M %u: the mix does not pack into the list\n", c.s.name, c.l.M);
        return 1;
      }
      const uint32_t n = uint32_t(need.size());
      std::vector<l0::Mem> rk, rv;
      std::vector<uint16_t> h(size_t(kRing) * c.s.nkv * kHD);
      for (uint32_t z = 0; z < n; ++z)
        for (int kv = 0; kv < 2; ++kv) {
          for (auto& x : h) x = to_bf(uni(rng));
          (kv ? rv : rk).emplace_back(ctx, l0::MemKind::Device, h.size() * 2);
          upload(ctx, (kv ? rv : rk).back().ptr(), h.data(), h.size() * 2);
        }
      const size_t qrow = size_t(c.s.nh) * kHD, krow = size_t(c.s.nkv) * kHD;
      std::vector<float> q(c.l.M * qrow), kb(c.l.M * krow), vb(c.l.M * krow);
      for (auto& x : q) x = uni(rng) * 2.0f;
      for (auto& x : kb) x = uni(rng);
      for (auto& x : vb) x = uni(rng);
      std::vector<rd::SeqsBlock> blocks;
      for (uint32_t z = 0; z < n; ++z)
        blocks.push_back({z, pk.row0[z], need[z], 3000 + 977 * z, need[z] - 1, 0, 0.0f, 0, 0});
      std::vector<const l0::Mem*> pk_k, pk_v;
      for (uint32_t z = 0; z < n; ++z) pk_k.push_back(&rk[z]), pk_v.push_back(&rv[z]);
      const std::vector<uint16_t> got = pass(c.s, c.l, blocks, q, kb, vb, pk_k, pk_v);
      for (uint32_t z = 0; z < n; ++z) {
        // the block alone at rows 0.. of the reference list, its ring as block 0's
        std::vector<float> qa(c.ref.M * qrow, 0.0f), ka(c.ref.M * krow, 0.0f), va(c.ref.M * krow, 0.0f);
        std::memcpy(qa.data(), q.data() + pk.row0[z] * qrow, need[z] * qrow * 4);
        std::memcpy(ka.data(), kb.data() + pk.row0[z] * krow, need[z] * krow * 4);
        std::memcpy(va.data(), vb.data() + pk.row0[z] * krow, need[z] * krow * 4);
        const std::vector<rd::SeqsBlock> alone = {{0, 0, need[z], blocks[z].pos, need[z] - 1, 0, 0.0f, 0, 0}};
        const std::vector<uint16_t> ref = pass(c.s, c.ref, alone, qa, ka, va, {&rk[z]}, {&rv[z]});
        const bool ok = std::memcmp(got.data() + pk.row0[z] * qrow, ref.data(), need[z] * qrow * 2) == 0;
        bool nonzero = false;
        for (size_t i = 0; i < need[z] * qrow; ++i) nonzero |= ref[i] != 0;
        all_ok &= ok && nonzero;
        if (!ok || !nonzero)
          std::printf("%s M %u SEQS %u: block %u (rows %u..%u) %s\n", c.s.name, c.l.M, c.l.seqs, z, pk.row0[z],
                      pk.row0[z] + need[z] - 1, ok ? "all zero" : "DIFFERS from alone");
      }
      std::printf("# %s M %u SEQS %u, %u blocks at rows", c.s.name, c.l.M, c.l.seqs, n);
      for (uint32_t z = 0; z < n; ++z) std::printf(" %u+%u", pk.row0[z], need[z]);
      std::printf(": checked against M %u alone\n", c.ref.M);
    }
  }
  std::printf("probe_df_attn_pack: %s\n", all_ok ? "every block bitwise alone" : "DIFFERS");
  return all_ok ? 0 : 1;
}
