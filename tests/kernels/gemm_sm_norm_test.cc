// gemm_sm_norm_test - gemm_sm's builds with the residual norm's finish in the activation load (gemm_sm.cl NORM_X,
// kernels::gemm_sm_norm_x_variant) against the pair they replace in a decode list.
//
// For every kSmallMTuning row kernels::gemm_sm_norm_x names (Qwen3.8's qkv||z, q||k||v and gate||up, one card's and a
// tp card's) at every built M up to 16, over random weights of the shape, random bf16 residual rows, random fold
// partials and a random (1 + w) norm weight:
//   A  prep_res_fold (S_PREV 4) -> prep_norm_finish -> the row's plain gemm_sm [-> prep_silu_mul's S 1 build]
//   B  prep_res_fold (S_PREV 4) -> the row's NORM_X build
// held BITWISE: the output's every slice (or, for one card's gate||up, the SiLU's bf16 rows), and for qkv||z the x rows
// the build writes for a||b against the finish's. The output buffers are filled with a NaN pattern before each run.
//
// usage: gemm_sm_norm_test [--only <substring of the variant name>] [--bench]
//   --bench  also one site's device time at M 1, 8 and 16: A's finish + linear (+ SiLU) against B's linear, each the
//            mean of a list of 100 sites after a warm-up list (no model load).
// Exit 1 on any failure; every config prints one line.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"

namespace {

constexpr uint32_t kNaN = 0x7fc00bad;   // the fill: a quiet NaN no kernel writes
constexpr uint32_t kG = 20, kSPrev = 4, kWg = 256, kSiluChunk = 256, kBenchSites = 100;

bool exists(const std::string& v) { return bool(std::ifstream(kernels::path(v), std::ios::binary)); }

struct Dev {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence fence{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
};

template <class T>
l0::Mem upload(Dev& d, const std::vector<T>& v) {
  l0::Mem m(d.ctx, l0::MemKind::Device, v.size() * sizeof(T));
  d.imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
  return m;
}
template <class T>
std::vector<T> download(Dev& d, const l0::Mem& m, size_t n) {
  std::vector<T> v(n);
  d.imm.copy(v.data(), m.ptr(), n * sizeof(T));
  return v;
}
void fill(Dev& d, const l0::Mem& m, uint32_t word = kNaN) {
  const std::vector<uint32_t> v(m.size() / 4, word);
  d.imm.copy(m.ptr(), v.data(), v.size() * 4);
}

// One launch to append: a kernel and its grid.
struct Launch {
  l0::Kernel* k;
  uint32_t gx, gy;
};
// The launches as one in-order list, `reps` times over; the host time of one execution in us.
double run(Dev& d, const std::vector<Launch>& ls, uint32_t reps = 1) {
  l0::CmdList list = l0::CmdList::regular(d.ctx);
  for (uint32_t r = 0; r < reps; ++r)
    for (const Launch& l : ls) list.launch(*l.k, l.gx, l.gy);
  list.close();
  const auto t0 = std::chrono::steady_clock::now();
  d.q.execute(list, &d.fence);
  d.fence.wait();
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

// A small positive f16 (2^-7 .. 2^-6), the size of a g64 int4 scale.
uint16_t scale_f16(std::mt19937& rng) { return uint16_t(0x2000u + rng() % 0x400u); }

// Random int4 weights of the row's shape: layout 0 GPTQ qweight [K/8][N] + f16 scales [K/64][N], layout 1 the 544-byte
// tiles [N/16][K/64][136 u32] with their 16 f16 scales at word 128.
struct Weights {
  std::vector<uint32_t> words;
  std::vector<uint16_t> scales;
};
Weights random_weights(const kernels::SmallMTuning& t, uint32_t seed) {
  std::mt19937 rng(seed);
  Weights w;
  const uint32_t G = t.K / 64;
  if (t.layout == 0) {
    w.words.resize(size_t(t.K / 8) * t.N);
    for (uint32_t& e : w.words) e = rng();
    w.scales.resize(size_t(G) * t.N);
    for (uint16_t& e : w.scales) e = scale_f16(rng);
  } else {
    w.words.resize(size_t(t.N / 16) * G * 136);
    for (size_t tile = 0; tile < size_t(t.N / 16) * G; ++tile) {
      uint32_t* p = w.words.data() + tile * 136;
      for (uint32_t i = 0; i < 128; ++i) p[i] = rng();
      for (uint32_t i = 128; i < 136; ++i) p[i] = uint32_t(scale_f16(rng)) | uint32_t(scale_f16(rng)) << 16;
    }
  }
  return w;
}

struct Row {
  const kernels::SmallMTuning* t;
  l0::Mem w, scales;
};

// One (row, M): A against B, bitwise; with `bench` the site's time both ways. Returns the failures.
int check(Dev& d, Row& row, uint32_t M, bool bench) {
  const kernels::SmallMTuning& t = *row.t;
  const uint32_t K = t.K, N = t.N, S = kernels::gemm_sm_out_s(t), I = N / 2;
  const bool silu = kernels::gemm_sm_silu_out(M, t), xo = kernels::gemm_sm_norm_x_out(t);
  const std::string plain = kernels::gemm_sm_variant(M, t), nx = kernels::gemm_sm_norm_x_variant(M, t, kG);
  const std::string fold_v = kernels::prep_res_fold_variant(M, K, kSPrev, kG);
  const std::string fin_v = kernels::prep_norm_finish_variant(M, K, kG, kG);
  const std::string silu_v = kernels::prep_silu_mul_s1_variant(M, I);
  if (!exists(plain) && !exists(nx)) {
    std::printf("%s: not built here, skipped\n", nx.c_str());
    return 0;
  }
  for (const std::string& v : {plain, nx, fold_v, fin_v})
    if (!exists(v)) {
      std::fprintf(stderr, "%s: %s is not built\n", nx.c_str(), v.c_str());
      return 1;
    }
  if (silu && !exists(silu_v)) {
    std::fprintf(stderr, "%s: %s is not built\n", nx.c_str(), silu_v.c_str());
    return 1;
  }

  const uint32_t seed = 1000 * M + N / 64;
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ud(-0.05f, 0.05f);
  std::vector<float> partials(size_t(kSPrev) * M * K), norm_w(K);
  for (float& e : partials) e = 0.25f * nd(rng);
  for (float& e : norm_w) e = 1.0f + ud(rng);
  std::vector<uint16_t> resid(size_t(M) * K);
  for (uint16_t& e : resid) e = common::f32_to_bf16(nd(rng));

  l0::Mem pbuf = upload(d, partials), wbuf = upload(d, norm_w);
  l0::Mem ra = upload(d, resid), rb = upload(d, resid);   // each path folds its own copy in place
  l0::Mem sa(d.ctx, l0::MemKind::Device, size_t(kG) * M * 4), sb(d.ctx, l0::MemKind::Device, size_t(kG) * M * 4);
  l0::Mem xa(d.ctx, l0::MemKind::Device, size_t(M) * K * 2), xb(d.ctx, l0::MemKind::Device, size_t(M) * K * 2);
  const size_t out_floats = size_t(S) * M * N;
  l0::Mem oa(d.ctx, l0::MemKind::Device, out_floats * 4), ob(d.ctx, l0::MemKind::Device, out_floats * 4);
  // the SiLU's rows: A's after prep_silu_mul, B's straight from the linear
  l0::Mem ya(d.ctx, l0::MemKind::Device, size_t(M) * I * 2), yb(d.ctx, l0::MemKind::Device, size_t(M) * I * 2);
  for (const l0::Mem* m : {&xa, &oa, &ob, &ya}) fill(d, *m);
  for (const l0::Mem* m : {&xb, &yb}) fill(d, *m, ~0u);   // another fill: rows neither side wrote differ

  l0::Module fold_m(d.ctx, kernels::path(fold_v)), fin_m(d.ctx, kernels::path(fin_v));
  l0::Module plain_m(d.ctx, kernels::path(plain)), nx_m(d.ctx, kernels::path(nx));
  const char* entry = kernels::gemm_sm_entry(M, t);
  const uint32_t lwg = kernels::gemm_sm_wg_size(M, t), gx = N / kernels::gemm_sm_cols(M, t), gy = kernels::gemm_sm_grid_y(t);
  l0::Kernel fold_a = fold_m.kernel("prep_res_fold"), fold_b = fold_m.kernel("prep_res_fold");
  l0::Kernel fin = fin_m.kernel("prep_norm_finish");
  l0::Kernel lin_a = plain_m.kernel(entry), lin_b = nx_m.kernel(entry);
  for (l0::Kernel* k : {&fold_a, &fold_b, &fin}) k->group_size(kWg);
  lin_a.group_size(lwg);
  lin_b.group_size(lwg);
  fold_a.arg_ptr(0, pbuf.ptr());
  fold_a.arg_ptr(1, ra.ptr());
  fold_a.arg_ptr(2, sa.ptr());
  fold_b.arg_ptr(0, pbuf.ptr());
  fold_b.arg_ptr(1, rb.ptr());
  fold_b.arg_ptr(2, sb.ptr());
  fin.arg_ptr(0, sa.ptr());
  fin.arg_ptr(1, ra.ptr());
  fin.arg_ptr(2, wbuf.ptr());
  fin.arg_ptr(3, xa.ptr());
  const void* scales = t.layout == 0 ? row.scales.ptr() : row.w.ptr();
  lin_a.arg_ptr(0, row.w.ptr());
  lin_a.arg_ptr(1, scales);
  lin_a.arg_ptr(2, xa.ptr());
  lin_a.arg_ptr(3, oa.ptr());
  lin_b.arg_ptr(0, row.w.ptr());
  lin_b.arg_ptr(1, scales);
  lin_b.arg_ptr(2, rb.ptr());
  lin_b.arg_ptr(3, silu ? yb.ptr() : ob.ptr());
  lin_b.arg_ptr(4, sb.ptr());
  lin_b.arg_ptr(5, wbuf.ptr());
  if (xo) lin_b.arg_ptr(6, xb.ptr());
  std::vector<Launch> a = {{&fold_a, kG, M}, {&fin, kG, M}, {&lin_a, gx, gy}};
  std::vector<Launch> b = {{&fold_b, kG, M}, {&lin_b, gx, gy}};
  std::unique_ptr<l0::Module> silu_m;
  std::unique_ptr<l0::Kernel> silu_k;
  if (silu) {
    silu_m = std::make_unique<l0::Module>(d.ctx, kernels::path(silu_v));
    silu_k = std::make_unique<l0::Kernel>(*silu_m, "prep_silu_mul");
    silu_k->group_size(kWg);
    silu_k->arg_ptr(0, oa.ptr());
    silu_k->arg_ptr(1, ya.ptr());
    a.push_back({silu_k.get(), (I + kSiluChunk - 1) / kSiluChunk, M});
  }
  run(d, a);
  run(d, b);

  int bad = 0;
  size_t n = 0, diff = 0;
  if (silu) {
    const std::vector<uint16_t> ga = download<uint16_t>(d, ya, size_t(M) * I), gb = download<uint16_t>(d, yb, size_t(M) * I);
    n = ga.size();
    for (size_t i = 0; i < n; ++i) diff += ga[i] != gb[i];
  } else {
    const std::vector<uint32_t> ga = download<uint32_t>(d, oa, out_floats), gb = download<uint32_t>(d, ob, out_floats);
    n = ga.size();
    for (size_t i = 0; i < n; ++i) diff += ga[i] != gb[i] || ga[i] == kNaN;
  }
  bad += diff != 0;
  size_t xdiff = 0;
  if (xo) {
    const std::vector<uint16_t> ga = download<uint16_t>(d, xa, size_t(M) * K), gb = download<uint16_t>(d, xb, size_t(M) * K);
    for (size_t i = 0; i < ga.size(); ++i) xdiff += ga[i] != gb[i];
    bad += xdiff != 0;
  }
  std::printf("%s M=%u: %s %zu / %zu differ%s%s\n", nx.c_str(), M, silu ? "SiLU rows (bf16)" : "output (fp32)", diff, n,
              xo ? (xdiff ? ", x rows DIFFER" : ", x rows bitwise") : "", bad ? "  FAIL" : "  bitwise");

  if (bench) {
    // the site without the fold, which both keep
    std::vector<Launch> sa_l(a.begin() + 1, a.end()), sb_l(b.begin() + 1, b.end());
    run(d, sa_l, kBenchSites);
    run(d, sb_l, kBenchSites);
    const double ua = run(d, sa_l, kBenchSites) / kBenchSites, ub = run(d, sb_l, kBenchSites) / kBenchSites;
    std::printf("  bench M=%u: finish + linear%s %.2f us, NORM_X linear %.2f us a site (%+.2f)\n", M,
                silu ? " + SiLU" : "", ua, ub, ub - ua);
  }
  return bad;
}

}  // namespace

int main(int argc, char** argv) {
  std::string only;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
    else if (!std::strcmp(argv[i], "--bench")) bench = true;
    else {
      std::fprintf(stderr, "usage: gemm_sm_norm_test [--only <substring>] [--bench]\n");
      return 2;
    }
  }
  Dev d;
  int bad = 0, configs = 0;
  for (const kernels::SmallMTuning& t : kernels::kSmallMTuning) {
    std::vector<unsigned> ms;
    for (unsigned M : kernels::gemm_sm_built_m(t))
      if (kernels::gemm_sm_norm_x(M, t) && kernels::gemm_sm_norm_x_variant(M, t, kG).find(only) != std::string::npos)
        ms.push_back(M);
    if (ms.empty()) continue;
    const Weights w = random_weights(t, t.N);
    Row row{&t, upload(d, w.words),
            l0::Mem(d.ctx, l0::MemKind::Device, std::max<size_t>(w.scales.size() * 2, 64))};
    if (!w.scales.empty()) d.imm.copy(row.scales.ptr(), w.scales.data(), w.scales.size() * 2);
    for (unsigned M : ms) {
      bad += check(d, row, M, bench && (M == 1 || M == 8 || M == 16));
      ++configs;
    }
  }
  CHECK(configs > 0);
  std::printf("gemm_sm_norm_test: %d configs, %d failing\n", configs, bad);
  return bad ? 1 : 0;
}
