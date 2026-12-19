// Inkling's int8 prompt pass with its operands from fp32 (runtime/prefill/fp32_operands.h: ink_mix, ink_ctrl,
// ink_wo), against the CPU reference of the rotation and quantisation (tests/kernels/rotq_ref.h: signs D_K, H_256,
// 1 / 16; one scale a row, or a 64-k group's):
//   - ink_int8.cl's quantisers over fp32 rows (`_F32`, K 1536 / 2304 / 3072): every word and scale the reference's;
//     rows of bf16 values give the bf16 form's bytes (one scale a row);
//   - the prompt glue's `_Q` / `_Q64` builds (one card's and a tp card's): ink_depth_mix_norm (three streams),
//     ink_norm, ink_post_mix_norm write the bf16 form's rows bitwise, and their int8 rows and scales are the
//     reference's of the fp32 row the `_DUMP` build dumps (whose rounding is the bf16 row); ink_prefill_controller's
//     int8 rows likewise, its bf16 rows the rounding of that fp32 row (its mixes stay fp32: they may part from the bf16
//     form's rows - counted and printed, within 2 bf16 ulp);
//   - the prompt flash's `_F32` forms (one card and tp, window and full, the bf16 and the int8 cache's int8-score
//     form): every fp32 value rounds to the bf16 form's word.
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/inkling2_kernels.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "rotq_ref.h"

namespace {
namespace ink = kernels::inkling2;
using D = ink::D;
using common::bf16_to_f32;
using common::f32_to_bf16;
constexpr uint32_t H = D::hidden;

float ink_sign(uint32_t k) { return ((k * 2654435761u) >> 15) & 1u ? -1.0f : 1.0f; }

// the reference's int8 words and scales of `rows` fp32 rows of width k (one scale a row, or a 64-k group's)
void reference(const float* f, uint32_t rows, uint32_t k, bool g64, std::vector<int8_t>& q, std::vector<float>& s) {
  std::vector<float> sgn(k);
  for (uint32_t i = 0; i < k; ++i) sgn[i] = ink_sign(i);
  q.assign(size_t(rows) * k, 0);
  s.assign(size_t(rows) * (g64 ? k / 64 : 1), 0.f);
  for (uint32_t r = 0; r < rows; ++r) {
    std::vector<float> v(f + size_t(r) * k, f + size_t(r + 1) * k);
    rotq_ref::rotate(v, 256, 1.0f / 16.0f, sgn.data());
    if (g64)
      rotq_ref::quant_g64(v, q.data() + size_t(r) * k, s.data() + size_t(r) * (k / 64));
    else
      s[r] = rotq_ref::quant_row(v, q.data() + size_t(r) * k);
  }
}

// mismatching words / scales between a device's int8 rows and the reference's
size_t differ(const std::vector<int8_t>& q, const std::vector<float>& s, const std::vector<int8_t>& wq,
              const std::vector<float>& ws) {
  size_t n = 0;
  for (size_t i = 0; i < wq.size(); ++i) n += q[i] != wq[i];
  for (size_t i = 0; i < ws.size(); ++i) n += std::bit_cast<uint32_t>(s[i]) != std::bit_cast<uint32_t>(ws[i]);
  return n;
}
}  // namespace

int main() {
  l0::Context ctx(0);
  auto list = l0::CmdList::immediate(ctx);
  std::mt19937 rng(11);
  std::normal_distribution<float> g(0.f, 1.f);
  const auto upload = [&](const auto& v) {
    l0::Mem m(ctx, l0::MemKind::Device, std::max<size_t>(v.size() * sizeof(v[0]), 64));
    list.copy(m.ptr(), v.data(), v.size() * sizeof(v[0]));
    return m;
  };
  const auto read = [&](const l0::Mem& m, auto zero, size_t n) {
    std::vector<decltype(zero)> v(n);
    list.copy(v.data(), m.ptr(), n * sizeof(zero));
    return v;
  };
  const auto run = [&](l0::Module& module, const char* entry, uint32_t group, uint32_t gx, uint32_t gy, uint32_t gz,
                       auto... args) {
    auto k = module.kernel(entry);
    k.group_size(group);
    uint32_t i = 0;
    const auto set = [&](auto a) {
      if constexpr (std::is_pointer_v<decltype(a)> || std::is_null_pointer_v<decltype(a)>) k.arg_ptr(i++, a);
      else k.arg(i++, a);
    };
    (set(args), ...);
    list.launch(k, gx, gy, gz);
  };

  // 1. ink_int8.cl's quantisers over fp32 rows
  for (const uint32_t K : {1536u, 2304u, 3072u}) {
    constexpr uint32_t M = 37;
    std::vector<float> x(size_t(M) * K), xb(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = g(rng) * (i % 97 == 3 ? 20.f : 1.f);
      xb[i] = bf16_to_f32(f32_to_bf16(x[i]));
    }
    std::vector<uint16_t> xw(x.size());
    for (size_t i = 0; i < x.size(); ++i) xw[i] = f32_to_bf16(x[i]);
    auto xd = upload(x), xbd = upload(xb), xwd = upload(xw);
    l0::Mem q(ctx, l0::MemKind::Device, size_t(M) * K), sc(ctx, l0::MemKind::Device, size_t(M) * (K / 64) * 4);
    l0::Module f32m(ctx, kernels::path("ink_int8_K" + std::to_string(K) + "_F32"));
    l0::Module bf16m(ctx, kernels::path("ink_int8_K" + std::to_string(K)));
    for (const bool grouped : {false, true}) {
      const char* entry = grouped ? "ink_quant_rot_g64" : "ink_quant_rot";
      const size_t ns = size_t(M) * (grouped ? K / 64 : 1);
      std::vector<int8_t> wq;
      std::vector<float> ws;
      reference(x.data(), M, K, grouped, wq, ws);
      run(f32m, entry, 16 * K / 256, M, 1, 1, xd.ptr(), q.ptr(), sc.ptr());
      const size_t bad = differ(read(q, int8_t{}, wq.size()), read(sc, 0.f, ns), wq, ws);
      std::printf("ink_int8_K%u_F32 %s: %zu of %zu words / scales differ from rotq_ref\n", K, entry, bad,
                  wq.size() + ns);
      CHECK_EQ(bad, 0u);
      if (!grouped) {   // bf16 values as fp32: the bf16 form's bytes
        run(f32m, entry, 16 * K / 256, M, 1, 1, xbd.ptr(), q.ptr(), sc.ptr());
        const auto fq = read(q, int8_t{}, wq.size());
        const auto fs = read(sc, 0.f, ns);
        run(bf16m, entry, 16 * K / 256, M, 1, 1, xwd.ptr(), q.ptr(), sc.ptr());
        CHECK(fq == read(q, int8_t{}, wq.size()));
        CHECK(fs == read(sc, 0.f, ns));
      }
    }
  }

  // 2. the prompt glue's `_Q` / `_Q64` builds, one card's and a tp card's
  for (const std::string& base : {std::string(ink::kPrefillGlue), std::string(ink::kTpPrefillGlue)}) {
    constexpr uint32_t rows = 37, count = 3;
    const float eps = 1e-6f;
    const auto values = [&](size_t n, float scale) {
      std::vector<float> v(n);
      for (size_t i = 0; i < n; ++i) v[i] = g(rng) * scale * (i % 89 == 5 ? 8.f : 1.f);
      return v;
    };
    auto bank = upload(values(size_t(count) * rows * H, 1.f)), last = upload(values(size_t(rows) * H, 1.f));
    auto query = upload(values(3 * H, .05f));
    std::vector<float> gm(3 * H);
    for (auto& v : gm) v = 1.f + .1f * g(rng);
    auto g0 = upload(std::vector<float>(gm.begin(), gm.begin() + H));
    auto g1 = upload(std::vector<float>(gm.begin() + H, gm.begin() + 2 * H));
    auto g2 = upload(std::vector<float>(gm.begin() + 2 * H, gm.end()));
    auto raw = upload(values(size_t(rows) * H, 1.f)), hist = upload(values(3 * H, 1.f));
    auto taps = upload(values(size_t(H) * 4, .3f));
    l0::Module plain(ctx, kernels::path(base)), qm(ctx, kernels::path(base + "_Q")),
        qd(ctx, kernels::path(base + "_Q_DUMP")), q64(ctx, kernels::path(base + "_Q64")),
        q64d(ctx, kernels::path(base + "_Q64_DUMP"));
    const size_t words = 3 * size_t(rows) * H;
    l0::Mem want(ctx, l0::MemKind::Device, words * 2), got(ctx, l0::MemKind::Device, words * 2);
    l0::Mem xq(ctx, l0::MemKind::Device, words), xq2(ctx, l0::MemKind::Device, words);
    l0::Mem xs(ctx, l0::MemKind::Device, 3 * rows * (H / 64) * 4), xs2(ctx, l0::MemKind::Device, xs.size());
    l0::Mem dump(ctx, l0::MemKind::Device, words * 4);
    // `streams` streams' rows: the plain form's bf16 rows `want`, the `_Q` build's `got` and its int8 rows; the
    // `_DUMP` build's fp32 rows. Checks every word.
    const auto check = [&](const char* what, uint32_t streams, bool g64, bool bf16_same) {
      const size_t n = size_t(streams) * rows * H, ns = size_t(streams) * rows * (g64 ? H / 64 : 1);
      const auto w = read(want, uint16_t{}, n), o = read(got, uint16_t{}, n);
      const auto f = read(dump, 0.f, n);
      size_t rounding = 0, moved = 0;
      int worst = 0;
      for (size_t i = 0; i < n; ++i) {
        rounding += f32_to_bf16(f[i]) != o[i];
        if (w[i] != o[i]) {
          ++moved;
          worst = std::max(worst, std::abs(int(int16_t(w[i])) - int(int16_t(o[i]))));
        }
      }
      std::vector<int8_t> rq;
      std::vector<float> rs;
      reference(f.data(), streams * rows, H, g64, rq, rs);
      const auto q1 = read(xq, int8_t{}, n), q2 = read(xq2, int8_t{}, n);
      const auto s1 = read(xs, 0.f, ns), s2 = read(xs2, 0.f, ns);
      const size_t bad = differ(q2, s2, rq, rs);
      std::printf("%s %s: bf16 rows %zu of %zu moved from the bf16 form (worst %d ulp), dump rounding %zu off, int8 "
                  "rows / scales %zu off rotq_ref, _Q against _DUMP %s\n",
                  base.c_str(), what, moved, n, worst, rounding, bad, q1 == q2 && s1 == s2 ? "equal" : "DIFFER");
      CHECK_EQ(rounding, 0u);
      CHECK_EQ(bad, 0u);
      CHECK(q1 == q2 && s1 == s2);
      if (bf16_same) CHECK_EQ(moved, 0u);
      else CHECK(worst <= 2);
    };
    // ink_depth_mix_norm, three streams (grid: streams, rows)
    run(plain, "ink_depth_mix_norm", 128, 3, rows, 1, bank.ptr(), query.ptr(), want.ptr(), count, rows, eps, g0.ptr(),
        g1.ptr(), g2.ptr(), last.ptr(), 0u);
    run(qm, "ink_depth_mix_norm", 144, 3, rows, 1, bank.ptr(), query.ptr(), got.ptr(), count, rows, eps, g0.ptr(),
        g1.ptr(), g2.ptr(), last.ptr(), 0u, xq.ptr(), xs.ptr());
    run(qd, "ink_depth_mix_norm", 144, 3, rows, 1, bank.ptr(), query.ptr(), got.ptr(), count, rows, eps, g0.ptr(),
        g1.ptr(), g2.ptr(), last.ptr(), 0u, xq2.ptr(), xs2.ptr(), dump.ptr());
    check("ink_depth_mix_norm _Q", 3, false, true);
    // ink_norm, a weighted norm (layer 0's)
    run(plain, "ink_norm", 128, rows, 1, 1, raw.ptr(), nullptr, g0.ptr(), want.ptr(), eps);
    run(qm, "ink_norm", 144, rows, 1, 1, raw.ptr(), nullptr, g0.ptr(), got.ptr(), eps, xq.ptr(), xs.ptr());
    run(qd, "ink_norm", 144, rows, 1, 1, raw.ptr(), nullptr, g0.ptr(), got.ptr(), eps, xq2.ptr(), xs2.ptr(),
        dump.ptr());
    check("ink_norm _Q", 1, false, true);
    // ink_post_mix_norm over the attention residual, one scale a row and a 64-k group's
    for (const bool grouped : {false, true}) {
      l0::Module& a = grouped ? q64 : qm;
      l0::Module& b = grouped ? q64d : qd;
      run(plain, "ink_post_mix_norm", 128, rows, 1, 1, bank.ptr(), last.ptr(), query.ptr(), want.ptr(), g0.ptr(),
          count, rows, eps, raw.ptr(), hist.ptr(), taps.ptr(), nullptr, 0u);
      run(a, "ink_post_mix_norm", 144, rows, 1, 1, bank.ptr(), last.ptr(), query.ptr(), got.ptr(), g0.ptr(), count,
          rows, eps, raw.ptr(), hist.ptr(), taps.ptr(), nullptr, 0u, xq.ptr(), xs.ptr());
      run(b, "ink_post_mix_norm", 144, rows, 1, 1, bank.ptr(), last.ptr(), query.ptr(), got.ptr(), g0.ptr(), count,
          rows, eps, raw.ptr(), hist.ptr(), taps.ptr(), nullptr, 0u, xq2.ptr(), xs2.ptr(), dump.ptr());
      check(grouped ? "ink_post_mix_norm _Q64" : "ink_post_mix_norm _Q", 1, grouped, true);
    }
    // ink_prefill_controller, three streams, from ink_mix_cat's mixes (bf16 rows, and the same values as fp32 in
    // the `_Q` builds)
    {
      std::vector<uint16_t> rank(3 * size_t(rows) * 64), fw(6 * size_t(H) * 64), msg(words), mix_b(words);
      for (auto& v : rank) v = f32_to_bf16(g(rng));
      for (auto& v : fw) v = f32_to_bf16(.05f * g(rng));
      for (auto& v : msg) v = f32_to_bf16(g(rng));
      for (auto& v : mix_b) v = f32_to_bf16(g(rng));
      std::vector<float> mix_f(words);
      for (size_t i = 0; i < words; ++i) mix_f[i] = bf16_to_f32(mix_b[i]);
      auto rk = upload(rank), wd = upload(fw), md = upload(msg);
      const auto* w0 = static_cast<const uint16_t*>(wd.ptr());
      const size_t wn = size_t(H) * 64;
      for (const bool grouped : {false, true}) {
        l0::Module& a = grouped ? q64 : qm;
        l0::Module& b = grouped ? q64d : qd;
        auto mb = upload(mix_b), mf = upload(mix_f), mf2 = upload(mix_f);
        run(plain, "ink_prefill_controller", 128, (rows + 7) / 8, 3, 1, rk.ptr(), mb.ptr(), md.ptr(), want.ptr(), w0,
            w0 + wn, w0 + 2 * wn, w0 + 3 * wn, w0 + 4 * wn, w0 + 5 * wn, g0.ptr(), g1.ptr(), g2.ptr(), rows, eps, 0u);
        run(a, "ink_prefill_controller", 128, (rows + 7) / 8, 3, 1, rk.ptr(), mf.ptr(), md.ptr(), got.ptr(), w0,
            w0 + wn, w0 + 2 * wn, w0 + 3 * wn, w0 + 4 * wn, w0 + 5 * wn, g0.ptr(), g1.ptr(), g2.ptr(), rows, eps, 0u,
            xq.ptr(), xs.ptr());
        run(b, "ink_prefill_controller", 128, (rows + 7) / 8, 3, 1, rk.ptr(), mf2.ptr(), md.ptr(), got.ptr(), w0,
            w0 + wn, w0 + 2 * wn, w0 + 3 * wn, w0 + 4 * wn, w0 + 5 * wn, g0.ptr(), g1.ptr(), g2.ptr(), rows, eps, 0u,
            xq2.ptr(), xs2.ptr(), dump.ptr());
        check(grouped ? "ink_prefill_controller _Q64" : "ink_prefill_controller _Q", 3, grouped, false);
      }
    }
  }

  // 3. the prompt flash's `_F32` forms: each fp32 value rounds to the bf16 form's word
  {
    constexpr uint32_t pos = 4091, rows = 37, depth = pos + rows;
    for (const bool tp : {false, true}) {
      const uint32_t qh = tp ? D::q_heads / 2 : D::q_heads, kvh = tp ? D::kv_heads / 2 : D::kv_heads;
      const uint32_t qn = qh * D::head_dim, kvn = kvh * D::head_dim;
      std::vector<float> q(size_t(rows) * qn), gate(q.size()), rel(size_t(rows) * qh * D::relative_dim),
          table(size_t(D::relative_dim) * D::relative_extent), sink(size_t(rows) * 64);
      for (auto& v : q) v = .25f * g(rng);
      for (auto& v : gate) v = g(rng);
      for (auto& v : rel) v = .25f * g(rng);
      for (auto& v : table) v = .25f * g(rng);
      for (auto& v : sink) v = g(rng) + 4.f;
      auto qd = upload(q), gd = upload(gate), rd = upload(rel), td = upload(table), sd = upload(sink);
      l0::Mem ob(ctx, l0::MemKind::Device, q.size() * 2), of(ctx, l0::MemKind::Device, q.size() * 4);
      for (const auto& [local, kv8] : {std::pair{true, false}, {false, false}, {false, true}}) {
        const uint32_t cache = local ? ink::kWindowRing : depth;
        l0::Mem kc(ctx, l0::MemKind::Device, size_t(cache) * kvn * (kv8 ? 1 : 2)), vc(ctx, l0::MemKind::Device, kc.size());
        l0::Mem ks(ctx, l0::MemKind::Device, size_t(cache) * kvh * 2), vs(ctx, l0::MemKind::Device, ks.size());
        if (kv8) {
          std::vector<int8_t> c(size_t(cache) * kvn);
          for (auto& v : c) v = int8_t(int(rng() % 255) - 127);
          list.copy(kc.ptr(), c.data(), c.size());
          for (auto& v : c) v = int8_t(int(rng() % 255) - 127);
          list.copy(vc.ptr(), c.data(), c.size());
          std::vector<uint16_t> s(size_t(cache) * kvh);
          for (auto& v : s) v = f32_to_bf16(std::ldexp(1.f + float(rng() % 64) / 64.f, -8));
          list.copy(ks.ptr(), s.data(), s.size() * 2);
          list.copy(vs.ptr(), s.data(), s.size() * 2);
        } else {
          std::vector<uint16_t> c(size_t(cache) * kvn);
          for (auto& v : c) v = f32_to_bf16(.5f * g(rng));
          list.copy(kc.ptr(), c.data(), c.size() * 2);
          for (auto& v : c) v = f32_to_bf16(.5f * g(rng));
          list.copy(vc.ptr(), c.data(), c.size() * 2);
        }
        const std::string stem = (tp ? ink::tp_prefill_attn(local) : ink::prefill_attn(local)) +
                                 (kv8 ? "_KV8_I8S_PAIR" : "_PAIR");
        for (const bool f32 : {false, true}) {
          l0::Module m(ctx, kernels::path(stem + (f32 ? "_F32" : "")));
          void* out = f32 ? of.ptr() : ob.ptr();
          if (kv8)
            run(m, "kol_pf_flash_attn", ink::kPrefillAttnGroup, (rows + 15) / 16, kvh, 1, qd.ptr(), kc.ptr(), vc.ptr(),
                ks.ptr(), vs.ptr(), out, pos, rows, rd.ptr(), td.ptr(), sd.ptr(), gd.ptr());
          else
            run(m, "kol_pf_flash_attn", ink::kPrefillAttnGroup, (rows + 15) / 16, kvh, 1, qd.ptr(), kc.ptr(), vc.ptr(),
                out, pos, rows, rd.ptr(), td.ptr(), sd.ptr(), gd.ptr());
        }
        const auto b = read(ob, uint16_t{}, q.size());
        const auto f = read(of, 0.f, q.size());
        size_t off = 0;
        for (size_t i = 0; i < b.size(); ++i) off += f32_to_bf16(f[i]) != b[i];
        std::printf("%s_F32: %zu of %zu fp32 values round off the bf16 form's word\n", stem.c_str(), off, b.size());
        CHECK_EQ(off, 0u);
      }
    }
  }
  std::puts("Inkling's fp32 operands: the quantisers, the glue's int8 rows and the flash's fp32 rows match the CPU "
            "reference and the bf16 forms");
}
