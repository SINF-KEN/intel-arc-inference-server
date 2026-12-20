// one card: Inkling's full-visit decode / verify attention at depth, kernels only - the
// production kol_attn pair beside probe builds of it (tools/probe/CMakeLists.txt). One arm is one list of `visits`
// launch pairs (decode + reduce), each visit on its OWN cache over incompressible random data, timed as interleaved
// rounds after a warm-up; the medians, the bytes the visits' caches hold over the time, and each arm's ratio to the
// first are printed. After each depth every arm runs once more and its outputs are compared word for word with arm
// 0's (0 bad words: bitwise the first arm).
//   probe_ink_attn_depth <M> <visits> <depths,...> <binary> [<binary> ...]
// The binary's name gives its form: _KV8 the int8 cache, _T<n>_ its key blocks (the partial table's TGT), _Q12KV4_ a
// tp card's half heads (every arm the first binary's heads).
//   probe_ink_attn_depth pf<rows> <visits> <depths,...> <binary> [<binary> ...]
// the prompt flash (kol_pf_flash_attn, a full visit's PAIR form) over a <rows>-row turn at each depth; a *_VERIFY
// binary walks the keys in 32 spans from the Control block (the deep verify's form), then kol_pf_flash_merge.
//   probe_ink_attn_depth rows<R>x<N> <visits> <depths,...> <binary> [<binary> ...]
// a row step's attention: R requests of N rows each, every request's first row at the depth, each on its own pages
// (full visits) or ring (a binary with W1024: the window visits); a kol_attn_M<R N>_..._ROWS binary (decode + reduce,
// a work-group a run) or a kol_pf_flash_attn_..._ROWS one (the DPAS row form over 32 spans, then the merge). The
// outputs are compared with arm 0's as the largest difference of a value in bf16 ulp of the larger magnitude.
// With one request (rows1x<N>) a kol_attn_M<N>_..._PAGED binary is a request's own verify build on its page table
// (an _RS2 one: its rows over grid z in two), what a lone verify runs without the row table.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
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
#include "runtime/batch_rows.h"
#include "runtime/control.h"

namespace {
using Clock = std::chrono::steady_clock;
constexpr uint32_t kHd = 128, kRel = 16, kRelBias = 1024, kRounds = 7;
uint32_t kQ = 24, kKv = 8;   // the heads, from the first binary's name: Q24KV8 one card, Q12KV4 a tp card's half

[[noreturn]] void fail(const std::string& what) {
  std::fprintf(stderr, "probe_ink_attn_depth: %s\n", what.c_str());
  std::exit(2);
}

// probe_kv8_decode's incompressible fill: one xorshift chunk copied at shifting offsets.
void seed(l0::Context& ctx, l0::CmdList& imm, void* dst, size_t bytes, uint32_t salt, uint32_t mask = ~0u,
          uint32_t set = 0) {
  const size_t chunk = 32ul << 20;
  l0::Mem host(ctx, l0::MemKind::Host, chunk + 256);
  auto* w = static_cast<uint32_t*>(host.ptr());
  uint32_t s = 0x9E3779B9u ^ salt;
  for (size_t i = 0; i < (chunk + 256) / 4; ++i) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    w[i] = (s & mask) | set;
  }
  uint32_t k = 0;
  for (size_t off = 0; off < bytes; off += chunk, ++k)
    imm.copy(static_cast<char*>(dst) + off, static_cast<char*>(host.ptr()) + (k * 68u) % 256u,
             std::min(chunk, bytes - off));
}

struct Arm {
  std::string binary;
  bool kv8 = false, verify = false;
  uint32_t tgt = 32;
  std::unique_ptr<l0::Module> module;
  std::unique_ptr<l0::Mem> part, out;
  std::unique_ptr<l0::CmdList> list;
  std::vector<l0::Kernel> kernels;
  std::vector<double> ms;
};
// A row step's attention arms (the rows<R>x<N> mode).
int rows_main(uint32_t R, uint32_t N, uint32_t visits, const std::vector<uint32_t>& depths,
              const std::vector<std::string>& binaries) {
  constexpr uint32_t kPage = 2048, kRing = 4096;
  const uint32_t kSpans = std::getenv("SPANS") ? uint32_t(std::stoul(std::getenv("SPANS"))) : 32;   // the DPAS form's
  const uint32_t M = R * N;
  if (R < 1 || N < 1 || N > 8 || M > 16) fail("rows: N 1..8 rows a request, at most 16 rows");
  const uint32_t pages = (*std::max_element(depths.begin(), depths.end()) + N + kPage - 1) / kPage;
  l0::Context ctx(0);
  l0::Queue queue(ctx);
  l0::Fence fence(queue);
  auto imm = l0::CmdList::immediate(ctx);
  struct RowArm {
    std::string binary;
    bool kv8 = false, window = false, flash = false, plain = false;
    uint32_t row_split = 1;
    std::unique_ptr<l0::Module> module;
    std::unique_ptr<l0::Mem> part, out;
    std::unique_ptr<l0::CmdList> list;
    std::vector<l0::Kernel> kernels;
    std::vector<double> ms;
  };
  std::vector<RowArm> arms(binaries.size());
  bool any8 = false, anyf = false, anyw = false;
  for (size_t a = 0; a < arms.size(); ++a) {
    RowArm& arm = arms[a];
    arm.binary = binaries[a];
    arm.plain = arm.binary.ends_with("_PAGED");
    if (!arm.binary.ends_with("_ROWS") && !arm.plain) fail(arm.binary + ": not a row form or a paged one");
    if (arm.plain && R != 1) fail(arm.binary + ": a request's own build takes one request (rows1x<N>)");
    arm.row_split = arm.binary.find("_RS2") != std::string::npos ? 2 : 1;
    arm.kv8 = arm.binary.find("_KV8") != std::string::npos;
    arm.window = arm.binary.find("_W1024") != std::string::npos;
    arm.flash = arm.binary.starts_with("kol_pf_flash_attn");
    (arm.window ? anyw : arm.kv8 ? any8 : anyf) = true;
    arm.module = std::make_unique<l0::Module>(ctx, kernels::path(arm.binary));
    arm.part = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(kQ) * std::max(kSpans, 32u) * M * (kHd + 2) * 4);   // kol_attn: 32 blocks
    arm.out = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(M) * kQ * kHd * 2);
  }
  // Each visit's own pool (R requests x `pages` pages, request r's at r x pages) or rings (R x 4096 rows).
  const size_t row_elems = size_t(kKv) * kHd, pool_rows = size_t(R) * pages * kPage, ring_rows = size_t(R) * kRing;
  std::vector<std::unique_ptr<l0::Mem>> k8, v8, ks, vs, k16, v16, kw, vw;
  for (uint32_t v = 0; v < visits; ++v) {
    if (any8) {
      for (auto* vec : {&k8, &v8}) {
        vec->push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, pool_rows * row_elems));
        seed(ctx, imm, vec->back()->ptr(), vec->back()->size(), 4 * v + (vec == &k8));
      }
      for (auto* vec : {&ks, &vs}) {
        vec->push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, pool_rows * kKv * 2));
        seed(ctx, imm, vec->back()->ptr(), vec->back()->size(), 4 * v + 2 + (vec == &ks), 0x03FF03FFu, 0x1C001C00u);
      }
    }
    const auto bf16 = [&](std::vector<std::unique_ptr<l0::Mem>>& vec, size_t n, uint32_t salt) {   // exponent near 1
      vec.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, n * row_elems * 2));
      seed(ctx, imm, vec.back()->ptr(), vec.back()->size(), salt, 0x807F807Fu, 0x3C003C00u);
    };
    if (anyf) {
      bf16(k16, pool_rows, 100 + 2 * v);
      bf16(v16, pool_rows, 101 + 2 * v);
    }
    if (anyw) {
      bf16(kw, ring_rows, 200 + 2 * v);
      bf16(vw, ring_rows, 201 + 2 * v);
    }
  }
  std::vector<uint32_t> table(size_t(R) * pages);
  for (uint32_t i = 0; i < table.size(); ++i) table[i] = i;
  l0::Mem page_table(ctx, l0::MemKind::Device, table.size() * 4);
  imm.copy(page_table.ptr(), table.data(), table.size() * 4);
  l0::Mem q(ctx, l0::MemKind::Device, size_t(M) * kQ * kHd * 4), relq(ctx, l0::MemKind::Device, size_t(M) * kQ * kRel * 4),
      rel_table(ctx, l0::MemKind::Device, size_t(kRel) * kRelBias * 4),
      sinks(ctx, l0::MemKind::Device, size_t(M) * 64 * 4), gate(ctx, l0::MemKind::Device, size_t(M) * kQ * kHd * 4);
  for (l0::Mem* m : {&q, &relq, &rel_table, &sinks, &gate})
    seed(ctx, imm, m->ptr(), m->size(), 7, 0x807FFFFFu, 0x3D000000u);
  l0::Mem ctrl_mem(ctx, l0::MemKind::Host, sizeof(runtime::Control));
  auto* ctrl = static_cast<runtime::Control*>(ctrl_mem.ptr());
  std::memset(ctrl, 0, sizeof(*ctrl));
  ctrl->n_active = M;
  l0::Mem rows_mem(ctx, l0::MemKind::Host, sizeof(runtime::BatchRowTable));
  auto* rows = static_cast<runtime::BatchRowTable*>(rows_mem.ptr());
  const uint32_t ring_stride = kRing * kKv * kHd;

  const auto record = [&](RowArm& arm) {
    arm.kernels.clear();
    arm.list = std::make_unique<l0::CmdList>(l0::CmdList::regular(ctx));
    for (uint32_t v = 0; v < visits; ++v) {
      void* kc = (arm.window ? kw : arm.kv8 ? k8 : k16)[v]->ptr();
      void* vc = (arm.window ? vw : arm.kv8 ? v8 : v16)[v]->ptr();
      auto& f = arm.kernels.emplace_back(arm.module->kernel(arm.flash ? "kol_pf_flash_attn" : "kol_attn_decode"));
      uint32_t i = 0;
      if (arm.flash) {
        f.group_size(16 * 2 * 3);
        f.arg_ptr(i++, q.ptr());
      } else {
        f.group_size(128);
        f.arg_ptr(i++, ctrl);
        f.arg_ptr(i++, q.ptr());
      }
      f.arg_ptr(i++, kc);
      f.arg_ptr(i++, vc);
      if (arm.kv8) {
        f.arg_ptr(i++, ks[v]->ptr());
        f.arg_ptr(i++, vs[v]->ptr());
      }
      if (arm.flash) {
        f.arg_ptr(i++, arm.out->ptr());
        f.arg_ptr(i++, ctrl);
        f.arg_ptr(i++, relq.ptr());
        f.arg_ptr(i++, rel_table.ptr());
        f.arg_ptr(i++, sinks.ptr());
        f.arg_ptr(i++, gate.ptr());
        f.arg_ptr(i++, arm.part->ptr());
      } else {
        f.arg_ptr(i++, arm.part->ptr());
        f.arg_ptr(i++, relq.ptr());
        f.arg_ptr(i++, rel_table.ptr());
      }
      if (!arm.plain) {
        f.arg_ptr(i++, rows);
        f.arg(i++, ring_stride);
      }
      if (!arm.window) f.arg_ptr(i++, page_table.ptr());
      if (arm.flash) arm.list->launch(f, R, kKv, kSpans);
      else arm.list->launch(f, kKv, kSpans, arm.plain ? arm.row_split : R);
      auto& red = arm.kernels.emplace_back(arm.module->kernel(arm.flash ? "kol_pf_flash_merge" : "kol_attn_reduce"));
      red.group_size(kHd);
      if (arm.flash) {
        red.arg_ptr(0, arm.part->ptr());
        red.arg_ptr(1, arm.out->ptr());
        red.arg_ptr(2, ctrl);
        red.arg(3, kSpans);
        red.arg_ptr(4, sinks.ptr());
        red.arg_ptr(5, gate.ptr());
      } else {
        red.arg_ptr(0, ctrl);
        red.arg_ptr(1, arm.part->ptr());
        red.arg_ptr(2, arm.out->ptr());
        red.arg_ptr(3, sinks.ptr());
        red.arg_ptr(4, gate.ptr());
        if (!arm.plain) red.arg_ptr(5, rows);
      }
      arm.list->launch(red, kQ, M);
    }
    arm.list->close();
  };
  const auto replay = [&](RowArm& arm) {
    const auto t0 = Clock::now();
    queue.execute(*arm.list, &fence);
    fence.wait();
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  };
  const auto value = [](uint16_t b) {
    const uint32_t w = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
  };
  for (const uint32_t depth : depths) {
    ctrl->pos = depth;   // a request's own build's first row
    *rows = runtime::BatchRowTable{};
    for (uint32_t r = 0; r < R; ++r)
      for (uint32_t n = 0; n < N; ++n) {
        auto& row = rows->row[r * N + n];
        row.pos = depth + n;
        row.kv_base = r * pages * kPage;
        row.slot = r;
      }
    for (auto& arm : arms) {
      record(arm);
      arm.ms.clear();
      for (uint32_t w = 0; w < 2; ++w) replay(arm);
    }
    for (uint32_t r = 0; r < kRounds; ++r)
      for (size_t a = 0; a < arms.size(); ++a) {
        auto& arm = arms[(a + r) % arms.size()];
        arm.ms.push_back(replay(arm));
      }
    std::vector<std::vector<uint16_t>> outs;
    for (auto& arm : arms) {
      imm.fill(arm.out->ptr(), 0u, arm.out->size());
      replay(arm);
      outs.emplace_back(arm.out->size() / 2);
      imm.copy(outs.back().data(), arm.out->ptr(), arm.out->size());
    }
    double base = 0;
    for (size_t a = 0; a < arms.size(); ++a) {
      auto& arm = arms[a];
      std::sort(arm.ms.begin(), arm.ms.end());
      const double med = arm.ms[arm.ms.size() / 2];
      if (a == 0) base = med;
      double ulp = 0;
      for (size_t i = 0; i < outs[a].size(); ++i) {
        const float x = value(outs[a][i]), y = value(outs[0][i]);
        const float big = std::max(std::fabs(x), std::fabs(y));
        if (big > 0) ulp = std::max(ulp, double(std::fabs(x - y)) / std::ldexp(1.0, std::ilogb(big) - 7));
      }
      std::printf("depth %u rows %ux%u %u visits  %-66s %8.3f ms  %.3fx  max %.1f ulp\n", depth, R, N, visits,
                  arm.binary.c_str(), med, med / base, ulp);
    }
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) fail("usage: probe_ink_attn_depth <M> <visits> <depths,...> <binary> [<binary> ...]");
  if (std::string(argv[4]).find("_Q12KV4_") != std::string::npos) {
    kQ = 12;
    kKv = 4;
  }
  const std::string mode = argv[1];
  if (mode.rfind("rows", 0) == 0) {
    const auto x = mode.find('x');
    std::vector<uint32_t> depths;
    std::stringstream ss(argv[3]);
    for (std::string t; std::getline(ss, t, ',');) depths.push_back(uint32_t(std::stoul(t)));
    return rows_main(uint32_t(std::stoul(mode.substr(4, x - 4))), uint32_t(std::stoul(mode.substr(x + 1))),
                     uint32_t(std::stoul(argv[2])), depths, std::vector<std::string>(argv + 4, argv + argc));
  }
  const bool pf = mode.rfind("pf", 0) == 0;
  const uint32_t M = uint32_t(std::stoul(pf ? mode.substr(2) : mode)), visits = uint32_t(std::stoul(argv[2]));
  if (M < 1 || (!pf && M > 8) || visits < 1) fail("M is 1..8 (pf: any rows), visits >= 1");
  std::vector<uint32_t> depths;
  {
    std::stringstream ss(argv[3]);
    for (std::string t; std::getline(ss, t, ',');) depths.push_back(uint32_t(std::stoul(t)));
  }
  const uint32_t capacity = (*std::max_element(depths.begin(), depths.end()) + M + 255u) & ~255u;
  l0::Context ctx(0);
  l0::Queue queue(ctx);
  l0::Fence fence(queue);
  auto imm = l0::CmdList::immediate(ctx);

  std::vector<Arm> arms(argc - 4);
  bool any8 = false, any16 = false;
  for (size_t a = 0; a < arms.size(); ++a) {
    Arm& arm = arms[a];
    arm.binary = argv[4 + a];
    arm.kv8 = arm.binary.find("_KV8") != std::string::npos;   // not the head shape's Q24KV8
    arm.verify = arm.binary.ends_with("_VERIFY");
    const auto t = arm.binary.find("_T");
    if (!pf && t == std::string::npos) fail(arm.binary + ": no _T<n>_ in the name");
    if (!pf) arm.tgt = uint32_t(std::stoul(arm.binary.substr(t + 2)));
    if (pf) arm.tgt = arm.verify ? 32 : 1;   // the partials' spans
    (arm.kv8 ? any8 : any16) = true;
    arm.module = std::make_unique<l0::Module>(ctx, kernels::path(arm.binary));
    arm.part = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(kQ) * arm.tgt * M * (kHd + 2) * 4);
    arm.out = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(M) * kQ * kHd * 2);
  }
  // Each visit's own cache at `capacity` positions: int8 codes + fp16 scales, or bf16 rows.
  const size_t rows = size_t(capacity) * kKv * kHd;
  std::vector<std::unique_ptr<l0::Mem>> k8, v8, ks, vs, k16, v16;
  for (uint32_t v = 0; v < visits; ++v) {
    if (any8) {
      for (auto* vec : {&k8, &v8}) {
        vec->push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, rows));
        seed(ctx, imm, vec->back()->ptr(), rows, 4 * v + (vec == &k8));
      }
      for (auto* vec : {&ks, &vs}) {   // finite positive fp16 scales in the writer's range
        vec->push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(capacity) * kKv * 2));
        seed(ctx, imm, vec->back()->ptr(), vec->back()->size(), 4 * v + 2 + (vec == &ks), 0x03FF03FFu, 0x1C001C00u);
      }
    }
    if (any16)
      for (auto* vec : {&k16, &v16}) {   // bf16: random sign / mantissa, exponent near 1
        vec->push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, rows * 2));
        seed(ctx, imm, vec->back()->ptr(), rows * 2, 100 + 2 * v + (vec == &k16), 0x807F807Fu, 0x3C003C00u);
      }
  }
  l0::Mem q(ctx, l0::MemKind::Device, size_t(M) * kQ * kHd * 4), relq(ctx, l0::MemKind::Device, size_t(M) * kQ * kRel * 4),
      table(ctx, l0::MemKind::Device, size_t(kRel) * kRelBias * 4), sinks(ctx, l0::MemKind::Device, size_t(M) * 64 * 4),
      gate(ctx, l0::MemKind::Device, size_t(M) * kQ * kHd * 4);
  // f32 inputs of modest size: sign, a small exponent, random mantissa.
  for (l0::Mem* m : {&q, &relq, &table, &sinks, &gate}) seed(ctx, imm, m->ptr(), m->size(), 7, 0x807FFFFFu, 0x3D000000u);
  l0::Mem ctrl_mem(ctx, l0::MemKind::Host, sizeof(runtime::Control));
  auto* ctrl = static_cast<runtime::Control*>(ctrl_mem.ptr());
  std::memset(ctrl, 0, sizeof(*ctrl));
  ctrl->n_active = M;

  const auto record = [&](Arm& arm, uint32_t depth) {   // one list: every visit's decode then reduce (pf: flash, merge)
    arm.kernels.clear();
    arm.list = std::make_unique<l0::CmdList>(l0::CmdList::regular(ctx));
    for (uint32_t v = 0; v < visits && pf; ++v) {
      const uint32_t spans = arm.verify ? 32 : 1;
      auto& f = arm.kernels.emplace_back(arm.module->kernel("kol_pf_flash_attn"));
      f.group_size(16 * 2 * 3);
      uint32_t i = 0;
      f.arg_ptr(i++, q.ptr());
      f.arg_ptr(i++, (arm.kv8 ? k8 : k16)[v]->ptr());
      f.arg_ptr(i++, (arm.kv8 ? v8 : v16)[v]->ptr());
      if (arm.kv8) {
        f.arg_ptr(i++, ks[v]->ptr());
        f.arg_ptr(i++, vs[v]->ptr());
      }
      f.arg_ptr(i++, arm.out->ptr());
      if (arm.verify) {
        f.arg_ptr(i++, ctrl);
      } else {
        f.arg(i++, depth);
        f.arg(i++, M);
      }
      f.arg_ptr(i++, relq.ptr());
      f.arg_ptr(i++, table.ptr());
      f.arg_ptr(i++, sinks.ptr());
      f.arg_ptr(i++, gate.ptr());
      if (arm.verify) f.arg_ptr(i++, arm.part->ptr());
      arm.list->launch(f, (M + 15) / 16, kKv, spans);
      if (arm.verify) {
        auto& mg = arm.kernels.emplace_back(arm.module->kernel("kol_pf_flash_merge"));
        mg.group_size(kHd);
        mg.arg_ptr(0, arm.part->ptr());
        mg.arg_ptr(1, arm.out->ptr());
        mg.arg_ptr(2, ctrl);
        mg.arg(3, spans);
        mg.arg_ptr(4, sinks.ptr());
        mg.arg_ptr(5, gate.ptr());
        arm.list->launch(mg, kQ, M);
      }
    }
    for (uint32_t v = 0; v < visits && !pf; ++v) {
      auto& dec = arm.kernels.emplace_back(arm.module->kernel("kol_attn_decode"));
      dec.group_size(128);
      uint32_t i = 0;
      dec.arg_ptr(i++, ctrl);
      dec.arg_ptr(i++, q.ptr());
      dec.arg_ptr(i++, (arm.kv8 ? k8 : k16)[v]->ptr());
      dec.arg_ptr(i++, (arm.kv8 ? v8 : v16)[v]->ptr());
      if (arm.kv8) {
        dec.arg_ptr(i++, ks[v]->ptr());
        dec.arg_ptr(i++, vs[v]->ptr());
      }
      dec.arg_ptr(i++, arm.part->ptr());
      dec.arg_ptr(i++, relq.ptr());
      dec.arg_ptr(i++, table.ptr());
      arm.list->launch(dec, kKv, arm.tgt);
      auto& red = arm.kernels.emplace_back(arm.module->kernel("kol_attn_reduce"));
      red.group_size(128);
      red.arg_ptr(0, ctrl);
      red.arg_ptr(1, arm.part->ptr());
      red.arg_ptr(2, arm.out->ptr());
      red.arg_ptr(3, sinks.ptr());
      red.arg_ptr(4, gate.ptr());
      arm.list->launch(red, kQ, M);
    }
    arm.list->close();
  };
  const auto replay = [&](Arm& arm) {
    const auto t0 = Clock::now();
    queue.execute(*arm.list, &fence);
    fence.wait();
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  };
  for (const uint32_t depth : depths) {
    ctrl->pos = depth;
    for (auto& arm : arms) {
      record(arm, depth);
      arm.ms.clear();
      for (uint32_t w = 0; w < 2; ++w) replay(arm);
    }
    for (uint32_t r = 0; r < kRounds; ++r)
      for (size_t a = 0; a < arms.size(); ++a) {
        auto& arm = arms[(a + r) % arms.size()];
        arm.ms.push_back(replay(arm));
      }
    std::vector<std::vector<uint16_t>> outs;
    for (auto& arm : arms) {
      imm.fill(arm.out->ptr(), 0u, arm.out->size());
      replay(arm);
      outs.emplace_back(arm.out->size() / 2);
      imm.copy(outs.back().data(), arm.out->ptr(), arm.out->size());
    }
    double base = 0;
    for (size_t a = 0; a < arms.size(); ++a) {
      auto& arm = arms[a];
      std::sort(arm.ms.begin(), arm.ms.end());
      const double med = arm.ms[arm.ms.size() / 2];
      if (a == 0) base = med;
      size_t bad = 0;
      for (size_t i = 0; i < outs[a].size(); ++i) bad += outs[a][i] != outs[0][i];
      const double bytes = double(depth + M) * visits * kKv * (arm.kv8 ? 2 * kHd + 4 : 4 * kHd);
      std::printf("depth %u M %u %u visits  %-60s %8.3f ms  %6.1f GB/s  %.3fx  bad %zu\n", depth, M, visits,
                  arm.binary.c_str(), med, bytes / med / 1e6, med / base, bad);
    }
  }
  return 0;
}
