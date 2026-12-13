// probe_ink_forms - Inkling's hot decode kernels, each production build beside two builds of its own command line with
// one compiler option more (tools/probe/CMakeLists.txt): <name>_g256 (256 registers a thread) and <name>_nosched (IGC's
// pre-RA scheduler off). Neither option changes the source or its defines, so every output must be the production
// build's, bit for bit: each form runs once on the same inputs and its outputs are compared byte for byte; then the
// forms are timed on lists of launch sets over weight copies, caches or route sets past the L2, in rotating order after
// a warm-up. A form's line is the median round's us a launch set and its ratio to the production build's (below 1:
// faster).
//
//   probe_ink_forms [--depth N] [case ...]
//
// A case is <family><rows>[_tp], the engine's launches (runtime::inkling2::Engine::record_target) of:
//   qkv      the fused q / k / v / gate / relative / sink projection (gemm_sm_i8w; a tp card's one row gemv_i8w)
//   oproj    o_proj (one card's one row: with the output convolution and partial sum in its epilogue)
//   moe_nv   the routed experts of an NVFP4 layer: one row's gate || up and down (one card: down with the
//   moe_mx   convolution, _POST), more rows' union plan, gate || up, down and finish; one card's 16 rows the row
//            step's form (_ROWS); moe_mx the same on an MXFP8 layer. Rows share half their experts with the row before.
//   attn_w   a window visit, a full visit on the bf16 cache, a full visit on the int8 cache, at --depth positions
//   attn_f   (default 4096): decode + reduce, the decode over two row groups where the engine splits them (one card
//   attn_f8  from 4 rows, tp from 2). One card's full visits at 8 rows from 16,384 positions run the prompt flash's
//            verify form in the engine (already 256 registers), not these.
// rows 1, 8 or 16 (attention 1 or 8: a 16-row step's attention is the prompt flash's row form); _tp: a tp card's half.
// No case: every one. Exit 1 when a form's outputs differ from the production build's.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/bf16.h"
#include "common/expert_fp.h"
#include "kernels/inkling2_kernels.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "runtime/control.h"
#include "timer.h"

namespace {

namespace ink = kernels::inkling2;
using D = ink::D;
constexpr uint32_t H = D::hidden, kTop = D::top_k, kHd = D::head_dim;
constexpr const char* kForms[] = {"", "_g256", "_nosched"};
constexpr uint32_t kRouteSets = 16, kRounds = 9;

struct Rng {
  uint64_t s = 0x9E3779B97F4A7C15ull;
  uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return uint32_t(s >> 32);
  }
  float uniform(float lo, float hi) { return lo + (hi - lo) * float(next() >> 8) / float(1u << 24); }
};

struct Arg {
  const void* ptr;
  uint32_t value;
  bool is_value;
};
Arg P(const void* p) { return {p, 0, false}; }
Arg P(const l0::Mem& m) { return {m.ptr(), 0, false}; }
Arg U(uint32_t v) { return {nullptr, v, true}; }

struct Launch {
  std::string binary;
  const char* entry;
  uint32_t wg, gx, gy, gz;
  std::vector<Arg> args;
};

// One case: its buffers and launch sets (set i reads weight copy, cache or route set i; set 0 is the checked one).
struct Case {
  l0::Context& ctx;
  l0::CmdList& imm;
  Rng rng;
  std::vector<std::unique_ptr<l0::Mem>> mems;
  std::vector<std::vector<Launch>> sets;
  uint32_t reps = 0;                                                   // launch sets a timed list
  std::vector<const l0::Mem*> outputs;                                 // compared form against form
  std::vector<std::pair<const l0::Mem*, std::vector<uint8_t>>> state;  // read and written: restored before a check

  Case(l0::Context& c, l0::CmdList& i) : ctx(c), imm(i) {}
  l0::Mem& alloc(size_t bytes, l0::MemKind kind = l0::MemKind::Device) {
    return *mems.emplace_back(std::make_unique<l0::Mem>(ctx, kind, std::max<size_t>(bytes, 4)));
  }
  l0::Mem& upload(const void* p, size_t bytes) {
    l0::Mem& m = alloc(bytes);
    imm.copy(m.ptr(), p, bytes);
    return m;
  }
  template <class T>
  l0::Mem& upload(const std::vector<T>& v) {
    return upload(v.data(), v.size() * sizeof(T));
  }
  l0::Mem& out(size_t bytes) {
    l0::Mem& m = alloc(bytes);
    outputs.push_back(&m);
    return m;
  }
  template <class T>
  l0::Mem& kept(const std::vector<T>& v) {
    l0::Mem& m = upload(v);
    const auto* b = reinterpret_cast<const uint8_t*>(v.data());
    state.emplace_back(&m, std::vector<uint8_t>(b, b + v.size() * sizeof(T)));
    outputs.push_back(&m);
    return m;
  }
  std::vector<float> f32s(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = rng.uniform(lo, hi);
    return v;
  }
  std::vector<uint16_t> bf16s(size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = common::f32_to_bf16(rng.uniform(lo, hi));
    return v;
  }
  std::vector<uint8_t> bytes(size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& x : v) x = uint8_t(rng.next());
    return v;
  }
};

// Copies of `bytes` that together pass 256 MB, so a list's sets read past the L2 as the engine's layers do.
uint32_t copies_for(size_t bytes) { return uint32_t(std::max<size_t>(2, (size_t(256) << 20) / bytes + 1)); }

void qkv(Case& c, uint32_t m, bool tp) {
  const uint32_t heads = tp ? D::q_heads / 2 : D::q_heads, qn = heads * kHd, kvn = (tp ? D::kv_heads / 2 : D::kv_heads) * kHd;
  const uint32_t cols[6] = {qn, kvn, kvn, qn, heads * D::relative_dim, 64};   // q, k, v, gate, relative, sinks
  size_t bytes = 0;
  for (const uint32_t n : cols) bytes += size_t(H) * n;
  const uint32_t copies = copies_for(bytes);
  const auto host = c.bytes(size_t(H) * qn);   // every matrix the first K x n of it
  l0::Mem& x = c.upload(c.bf16s(size_t(m) * H, -1.f, 1.f));
  std::vector<const l0::Mem*> sc, o;
  for (const uint32_t n : cols) {
    sc.push_back(&c.upload(c.f32s(n, 1e-3f, 1e-2f)));
    o.push_back(&c.out(size_t(m) * n * 4));
  }
  const std::string name = tp ? ink::tp_qkv(m) : ink::qkv(m);
  const uint32_t groups = (2 * qn + 2 * kvn + cols[4] + 64) / 64;
  for (uint32_t i = 0; i < copies; ++i) {
    std::vector<const l0::Mem*> w;
    for (const uint32_t n : cols) w.push_back(&c.upload(host.data(), size_t(H) * n));
    c.sets.push_back({{name, m == 1 && tp ? "gemv_i8w" : "gemm_sm_i8w", 64, groups, 1, 1,
                       {P(*w[0]), P(*sc[0]), P(x), P(*o[0]), P(*w[1]), P(*sc[1]), P(x), P(*o[1]), P(*w[2]), P(*sc[2]),
                        P(x), P(*o[2]), P(*w[3]), P(*sc[3]), P(*o[3]), P(*w[4]), P(*sc[4]), P(*o[4]), P(*w[5]),
                        P(*sc[5]), P(*o[5])}}});
  }
  c.reps = std::max(4 * copies, 32u);
}

void oproj(Case& c, uint32_t m, bool tp) {
  const uint32_t K = (tp ? D::q_heads / 2 : D::q_heads) * kHd;
  const uint32_t copies = copies_for(size_t(K) * H);
  const auto host = c.bytes(size_t(K) * H);
  l0::Mem& sc = c.upload(c.f32s(H, 1e-3f, 1e-2f));
  l0::Mem& x = c.upload(c.bf16s(size_t(m) * K, -1.f, 1.f));
  l0::Mem& o = c.out(size_t(m) * H * 4);
  const bool post = !tp && m == 1;
  const l0::Mem* history = post ? &c.upload(c.f32s(3 * H, -1.f, 1.f)) : nullptr;
  const l0::Mem* taps = post ? &c.upload(c.f32s(4 * H, -.5f, .5f)) : nullptr;
  const l0::Mem* residual = post ? &c.upload(c.f32s(H, -1.f, 1.f)) : nullptr;
  const l0::Mem* next = post ? &c.out(H * 4) : nullptr;
  std::string name = post ? ink::attn_post() : tp ? ink::tp_o_proj(m) : ink::int8(m, K, H);
  uint32_t wg = 256, gx = H / 32;
  if (!post && !tp) {   // Engine::linear's launch
    const auto& t = *kernels::small_m_tuning(K, H, 1, 2);
    wg = kernels::gemm_sm_wg_size(t);
    gx = H / kernels::gemm_sm_cols(t);
  }
  for (uint32_t i = 0; i < copies; ++i) {
    l0::Mem& w = c.upload(host);
    std::vector<Arg> args{P(w), P(sc), P(x), P(o)};
    if (post) args.insert(args.end(), {P(*history), P(*taps), P(*residual), P(*next)});
    c.sets.push_back({{name, "gemm_sm_i8w", wg, gx, 1, 1, args}});
  }
  c.reps = std::max(4 * copies, 32u);
}

// One layer's 128 experts in the loader's tiles (16 columns x 64 k: codes, then the block scales; NVFP4 an expert's
// outer scale after its tiles), finite codes and scales in the checkpoints' range.
std::vector<uint32_t> experts(Rng& r, common::ExpertFpFormat format, size_t tiles) {
  const bool nv = format == common::ExpertFpFormat::Nvfp4;
  const uint32_t words = common::expert_fp_tile_words(format), codes = 32 * common::expert_fp_code_bits(format);
  const size_t stride = tiles * words + nv;
  std::vector<uint32_t> w(D::experts * stride);
  for (uint32_t e = 0; e < D::experts; ++e) {
    uint32_t* blk = w.data() + e * stride;
    for (size_t t = 0; t < tiles; ++t) {
      uint32_t* tile = blk + t * words;
      for (uint32_t i = 0; i < codes; ++i) {
        uint32_t v = r.next();
        for (uint32_t b = 0; b < 32 && !nv; b += 8)   // E4M3 codes: not the NaN encodings (0x7f, 0xff)
          if (((v >> b) & 0x7fu) == 0x7fu) v ^= 1u << b;
        tile[i] = v;
      }
      for (uint32_t i = codes; i < words; ++i)   // E4M3 0.5 .. 0.94, E8M0 2^-9 .. 2^-6
        tile[i] = nv ? 0x30303030u + (r.next() & 0x07070707u) : 0x76767676u + (r.next() & 0x03030303u);
    }
    if (nv) blk[stride - 1] = std::bit_cast<uint32_t>(.5f + float(e) / 256.f);
  }
  return w;
}

// m route rows (kolibri's 32-word rows: ids ascending, then their fp32 weights); each row keeps half the experts of the
// row before.
std::vector<uint32_t> routes(Rng& r, uint32_t m) {
  std::vector<uint32_t> rows(size_t(m) * 32, 0), prev;
  for (uint32_t row = 0; row < m; ++row) {
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < prev.size(); ++i) std::swap(prev[i], prev[i + r.next() % (prev.size() - i)]);
    for (uint32_t i = 0; i < prev.size() && ids.size() < kTop / 2; ++i) ids.push_back(prev[i]);
    while (ids.size() < kTop) {
      const uint32_t e = r.next() % D::experts;
      if (std::find(ids.begin(), ids.end(), e) == ids.end() && std::find(prev.begin(), prev.end(), e) == prev.end())
        ids.push_back(e);
    }
    std::sort(ids.begin(), ids.end());
    for (uint32_t k = 0; k < kTop; ++k) {
      rows[row * 32 + k] = ids[k];
      rows[row * 32 + 8 + k] = std::bit_cast<uint32_t>(r.uniform(.05f, .3f));
    }
    prev = ids;
  }
  return rows;
}

void moe(Case& c, uint32_t m, common::ExpertFpFormat format, bool tp) {
  const uint32_t inter = tp ? D::inter / 2 : D::inter;
  l0::Mem& w13 = c.upload(experts(c.rng, format, size_t(2 * inter / 16) * (H / 64)));
  l0::Mem& w2 = c.upload(experts(c.rng, format, size_t(H / 16) * (inter / 64)));
  l0::Mem& x = c.upload(c.bf16s(size_t(m) * H, -1.f, 1.f));
  l0::Mem& eh = c.out(size_t(m) * kTop * inter * 2);
  l0::Mem& history = c.upload(c.f32s(3 * H, -1.f, 1.f));
  l0::Mem& taps = c.upload(c.f32s(4 * H, -.5f, .5f));
  l0::Mem& residual = c.kept(c.f32s(size_t(m) * H, -1.f, 1.f));
  // one row: down's output; more: the rows' sums (tp: the card's part of them)
  l0::Mem& sums = c.out(size_t(m) * H * 4);
  const l0::Mem* plan = m > 1 ? &c.out(size_t(m) * kTop * 8) : nullptr;
  const l0::Mem* eo = m > 1 ? &c.out(size_t(m) * kTop * H * 4) : nullptr;   // the experts' outputs
  const bool row_step = !tp && m > 8;   // one card's 16 rows: the row step's build (one request's rows)
  std::vector<uint32_t> table(32 * 8, 0);   // runtime::BatchRowTable: 32 rows of 8 words, pos the first, slot 0
  for (uint32_t r = 0; r < m; ++r) table[r * 8] = r;
  const l0::Mem* rows = row_step ? &c.upload(table) : nullptr;
  const std::string name = tp ? ink::tp_moe(m, format) : row_step ? ink::moe_rows(m, format) : ink::moe(m, format);
  for (uint32_t i = 0; i < kRouteSets; ++i) {
    l0::Mem& route = c.upload(routes(c.rng, m));
    if (m == 1) {
      c.sets.push_back({{name, "kol_moe_gate_up", 256, kTop * inter / 32, 1, 1,
                         {P(route), P(x), P(w13), P(nullptr), P(eh)}}});
      if (tp)
        c.sets.back().push_back({name, "kol_moe_down", 128, H / 16, 1, 1, {P(route), P(eh), P(w2), P(nullptr), P(sums)}});
      else
        c.sets.back().push_back({name + "_POST", "kol_moe_down", 128, H / 16, 1, 1,
                                 {P(route), P(eh), P(w2), P(nullptr), P(sums), P(history), P(taps), P(residual),
                                  P(nullptr)}});
      continue;
    }
    std::vector<Arg> fin{P(route), P(*eo), P(history), P(taps), P(sums), P(residual), P(nullptr)};
    if (row_step) fin.insert(fin.end(), {P(*rows), U(3 * H)});
    c.sets.push_back({{name, "kol_moe_union_plan", D::experts, 1, 1, 1, {P(route), P(*plan)}},
                      {name, "kol_moe_union_gate_up", 256, inter / 32, m * kTop, 1, {P(*plan), P(x), P(w13), P(eh)}},
                      {name, "kol_moe_union_down", 64, H / 64, m * kTop, 1, {P(*plan), P(eh), P(w2), P(*eo)}},
                      {name, "kol_moe_union_finish", 128, H / 128, tp ? 1 : m, 1, fin}});
  }
  c.reps = 4 * kRouteSets;
}

void attn(Case& c, uint32_t m, char kind, bool tp, uint32_t depth) {
  const uint32_t qh = tp ? D::q_heads / 2 : D::q_heads, kvh = tp ? D::kv_heads / 2 : D::kv_heads;
  const bool window = kind == 'w', kv8 = kind == '8';
  const std::string base = (tp ? ink::tp_attn(m, window) : ink::attn(m, window)) + (kv8 ? "_KV8" : "");
  const uint32_t split = m > 1 && (tp || m >= ink::kOneCardAttnRowSplitFrom) ? ink::kTpAttnRowSplit : 1;
  const std::string decode = base + (split > 1 ? "_RS2" : "");
  const uint32_t positions = window ? ink::kWindowRing : (depth + m + 255) / 256 * 256;
  const size_t rows = size_t(positions) * kvh * kHd, scales = size_t(positions) * kvh * 2;
  const uint32_t copies = copies_for(kv8 ? 2 * (rows + scales) : 4 * rows);
  l0::Mem& ctrl_mem = c.alloc(sizeof(runtime::Control), l0::MemKind::Host);
  auto* ctrl = static_cast<runtime::Control*>(ctrl_mem.ptr());
  std::memset(ctrl, 0, sizeof(*ctrl));
  ctrl->pos = depth;
  ctrl->n_active = m;
  l0::Mem& q = c.upload(c.f32s(size_t(m) * qh * kHd, -.25f, .25f));
  l0::Mem& relq = c.upload(c.f32s(size_t(m) * qh * D::relative_dim, -.25f, .25f));
  l0::Mem& table = c.upload(c.f32s(size_t(D::relative_dim) * D::relative_extent, -.25f, .25f));
  l0::Mem& sinks = c.upload(c.f32s(size_t(m) * 64, -.25f, .25f));
  l0::Mem& gate = c.upload(c.f32s(size_t(m) * qh * kHd, -.25f, .25f));
  l0::Mem& part = c.out(size_t(qh) * ink::kPartitions * m * (kHd + 2) * 4);
  l0::Mem& o = c.out(size_t(m) * qh * kHd * 2);
  std::vector<uint8_t> codes;
  std::vector<uint16_t> cache, fp16;
  if (kv8) {
    codes = c.bytes(rows);
    fp16.resize(scales / 2);   // positive fp16 scales 2^-8 .. 2^-7
    for (auto& s : fp16) s = uint16_t(0x1C00u + (c.rng.next() & 0x3FFu));
  } else {
    cache = c.bf16s(rows, -1.f, 1.f);
  }
  for (uint32_t i = 0; i < copies; ++i) {
    std::vector<Arg> args{P(ctrl), P(q)};
    if (kv8)
      args.insert(args.end(), {P(c.upload(codes)), P(c.upload(codes)), P(c.upload(fp16)), P(c.upload(fp16))});
    else
      args.insert(args.end(), {P(c.upload(cache)), P(c.upload(cache))});
    args.insert(args.end(), {P(part), P(relq), P(table)});
    c.sets.push_back({{decode, "kol_attn_decode", 128, kvh, ink::kPartitions, split, args},
                      {base, "kol_attn_reduce", 128, qh, m, 1, {P(ctrl), P(part), P(o), P(sinks), P(gate)}}});
  }
  c.reps = std::max(4 * copies, 32u);
}

// The forms built beside the case's binaries; each checked against the production build's outputs, then timed.
int run(l0::Context& ctx, l0::Queue& queue, l0::Fence& fence, Case& c, const std::string& name) {
  struct Form {
    std::string suffix;
    std::map<std::string, std::unique_ptr<l0::Module>> modules;
    std::map<std::string, std::unique_ptr<l0::Kernel>> kernels;
    std::vector<std::vector<uint8_t>> outs;
    std::vector<double> us;
    std::unique_ptr<l0::CmdList> list;
  };
  std::vector<Form> forms;
  std::string binaries;
  for (const Launch& l : c.sets[0])
    if (binaries.find(l.binary + " ") == std::string::npos) binaries += l.binary + " ";
  for (const char* suffix : kForms) {
    bool built = true;
    for (const Launch& l : c.sets[0]) built = built && std::filesystem::exists(kernels::path(l.binary + suffix));
    if (built) forms.emplace_back().suffix = suffix;
    else std::printf("%s: no %s build\n", name.c_str(), *suffix ? suffix : "production");
  }
  if (forms.empty() || !forms[0].suffix.empty()) return 1;
  const auto append = [&](Form& f, l0::CmdList& list, const Launch& l) {
    const std::string bin = l.binary + f.suffix;
    auto& mod = f.modules[bin];
    if (!mod) mod = std::make_unique<l0::Module>(ctx, kernels::path(bin));
    auto& k = f.kernels[bin + ":" + l.entry];
    if (!k) k = std::make_unique<l0::Kernel>(mod->kernel(l.entry));
    k->group_size(l.wg);
    for (uint32_t i = 0; i < l.args.size(); ++i)
      if (l.args[i].is_value) k->arg(i, l.args[i].value);
      else k->arg_ptr(i, l.args[i].ptr);
    list.launch(*k, l.gx, l.gy, l.gz);
  };
  const auto execute = [&](l0::CmdList& list) {
    queue.execute(list, &fence);
    fence.wait();
  };
  for (Form& f : forms) {   // set 0 once from the same inputs
    for (const auto& [mem, init] : c.state) c.imm.copy(mem->ptr(), init.data(), init.size());
    for (const l0::Mem* o : c.outputs)
      if (std::none_of(c.state.begin(), c.state.end(), [&](const auto& s) { return s.first == o; }))
        c.imm.fill(o->ptr(), 0xFFFFFFFFu, o->size());
    l0::CmdList one = l0::CmdList::regular(ctx);
    for (const Launch& l : c.sets[0]) append(f, one, l);
    one.close();
    execute(one);
    for (const l0::Mem* o : c.outputs) {
      f.outs.emplace_back(o->size());
      c.imm.copy(f.outs.back().data(), o->ptr(), o->size());
    }
  }
  for (Form& f : forms) {
    f.list = std::make_unique<l0::CmdList>(l0::CmdList::regular(ctx));
    for (uint32_t r = 0; r < c.reps; ++r)
      for (const Launch& l : c.sets[r % c.sets.size()]) append(f, *f.list, l);
    f.list->close();
    for (int w = 0; w < 3; ++w) execute(*f.list);
  }
  for (uint32_t round = 0; round < kRounds; ++round)
    for (size_t j = 0; j < forms.size(); ++j) {
      Form& f = forms[(j + round) % forms.size()];
      Timer t;
      t.start();
      execute(*f.list);
      f.us.push_back(t.ms() * 1e3 / c.reps);
    }
  std::printf("%s: %s- %u launch sets over %zu weight copies / caches / route sets, %u rounds\n", name.c_str(),
              binaries.c_str(), c.reps, c.sets.size(), kRounds);
  int bad = 0;
  double base = 0;
  for (Form& f : forms) {
    std::sort(f.us.begin(), f.us.end());
    const double med = f.us[f.us.size() / 2];
    if (f.suffix.empty()) base = med;
    const bool same = f.outs == forms[0].outs;
    bad += !same;
    std::printf("  %-10s %9.2f us  %.3fx  %s\n", f.suffix.empty() ? "production" : f.suffix.c_str() + 1, med,
                med / base, same ? "bitwise" : "DIFFERS");
  }
  return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    uint32_t depth = 4096;
    std::vector<std::string> wanted, all;
    for (int a = 1; a < argc; ++a) {
      const std::string s = argv[a];
      if (s == "--depth" && a + 1 < argc) depth = uint32_t(std::stoul(argv[++a]));
      else wanted.push_back(s);
    }
    for (const bool tp : {false, true})
      for (const uint32_t m : {1u, 8u, 16u})
        for (const std::string f : {"qkv", "oproj", "moe_nv", "moe_mx", "attn_w", "attn_f", "attn_f8"})
          if (m != 16 || !f.starts_with("attn")) all.push_back(f + std::to_string(m) + (tp ? "_tp" : ""));
    if (wanted.empty()) wanted = all;
    l0::Context ctx(0);
    l0::Queue queue(ctx);
    l0::Fence fence(queue);
    auto imm = l0::CmdList::immediate(ctx);
    int bad = 0;
    for (const std::string& name : wanted) {
      if (std::find(all.begin(), all.end(), name) == all.end())
        throw std::runtime_error("unknown case " + name + " (<qkv|oproj|moe_nv|moe_mx|attn_w|attn_f|attn_f8><1|8|16>[_tp])");
      const bool tp = name.ends_with("_tp");
      const std::string core = tp ? name.substr(0, name.size() - 3) : name;
      // the family is the longest one the name starts with that leaves a row count (attn_f81: attn_f8 at one row;
      // attn_f8: attn_f at eight)
      std::string family;
      for (const std::string f : {"qkv", "oproj", "moe_nv", "moe_mx", "attn_w", "attn_f", "attn_f8"})
        if (core.starts_with(f) && core.size() > f.size() && f.size() > family.size()) family = f;
      const uint32_t m = uint32_t(std::stoul(core.substr(family.size())));
      Case c(ctx, imm);
      if (family == "qkv") qkv(c, m, tp);
      else if (family == "oproj") oproj(c, m, tp);
      else if (family == "moe_nv") moe(c, m, common::ExpertFpFormat::Nvfp4, tp);
      else if (family == "moe_mx") moe(c, m, common::ExpertFpFormat::Mxfp8, tp);
      else attn(c, m, family == "attn_w" ? 'w' : family == "attn_f" ? 'f' : '8', tp, depth);
      bad += run(ctx, queue, fence, c, name);
    }
    return bad ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "probe_ink_forms FAILED: %s\n", e.what());
    return 1;
  }
}
