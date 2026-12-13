// probe_i8_tile - pf_gemm_i8's work-group / sub-group tiles at the int8 prompt pass's dense linear shapes, no model.
// One linear is K x N walked in launches of `ns` columns (the walk's slabs; ns >= N: one launch over N rounded up to
// 256, Inkling's form), each slab's int8 weights at w8 + K n0 at pitch ns (the resident slabs' layout), out at pitch N
// through the linear's epilogue `epi`: f32 (plain), b16 (bf16 out), res (folded into a bf16 residual), silu (gate||up's
// SiLU into bf16 x at pitch N / 2), hcfin (the hyper-connection up-mix: N = 4 x hidden, its fin into bf16 x at pitch
// hidden, x's four streams from a bf16 [M][N] and the gate from a table; 128-row work-groups). Every arm's output words are compared with the first arm's; then the arms are
// timed interleaved.
//
//   probe_i8_tile --lin name:K:N:ns[:epi][,...] [--rows 2048,4096,8192] [--arms pf_gemm_i8,pf_gemm_i8_M128]
//                 [--rounds 7]
//
// An arm is an ocloc target with the entry pf_gemm_i8, its epilogue's binary the arm's name with _B16, _RES, _SILU or
// _HCFIN_D<hidden> after it; a name with _M128 in it has 128-row work-groups (grid M / 128). `name:S` (plain epilogue
// only): an I8_SPLITK binary over S slices of K into int32 partials, then pf_gemm_i8_skred into the out.
// Activations, weights and scales are random (kernel times do not depend on the values). Timing: each arm is the GPU
// span between two global timestamps around its launches on the in-order list; a warm-up pass, then `rounds` rounds
// with the arms in a rotating order. Medians.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"

namespace {

using runtime::prefill::arg_val;
using runtime::prefill::PtrArg;

std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> v;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, c)) v.push_back(tok);
  return v;
}
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Lin {
  std::string name, epi;
  uint32_t K, N, ns;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    int rounds = 7;
    std::string rows_s = "2048,4096,8192", arms_s = "pf_gemm_i8,pf_gemm_i8_M128", lin_s;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
      else if (a == "--rows" && i + 1 < argc) rows_s = argv[++i];
      else if (a == "--arms" && i + 1 < argc) arms_s = argv[++i];
      else if (a == "--lin" && i + 1 < argc) lin_s = argv[++i];
      else {
        std::fprintf(stderr, "usage: probe_i8_tile --lin name:K:N:ns[,...] [--rows 2048,4096,8192] "
                             "[--arms pf_gemm_i8,pf_gemm_i8_M128] [--rounds 7]\n");
        return 2;
      }
    }
    if (rounds < 1 || lin_s.empty()) throw std::runtime_error("--lin is required and --rounds must be >= 1");
    std::vector<uint32_t> rows;
    for (const std::string& r : split(rows_s, ',')) {
      const uint32_t m = uint32_t(std::atoi(r.c_str()));
      if (m == 0 || m % 256 != 0) throw std::runtime_error("--rows: each a positive multiple of 256");
      rows.push_back(m);
    }
    const uint32_t max_m = *std::max_element(rows.begin(), rows.end());
    std::vector<Lin> lins;
    for (const std::string& l : split(lin_s, ',')) {
      const std::vector<std::string> f = split(l, ':');
      if (f.size() != 4 && f.size() != 5) throw std::runtime_error("--lin " + l + ": name:K:N:ns[:epi]");
      Lin x{f[0], f.size() == 5 ? f[4] : "f32", uint32_t(std::atoi(f[1].c_str())), uint32_t(std::atoi(f[2].c_str())),
            uint32_t(std::atoi(f[3].c_str()))};
      if (x.K % 64 != 0 || x.N == 0 || x.ns % 256 != 0)
        throw std::runtime_error("--lin " + l + ": K a multiple of 64, ns of 256");
      if (x.epi != "f32" && x.epi != "b16" && x.epi != "res" && x.epi != "silu" && x.epi != "hcfin")
        throw std::runtime_error("--lin " + l + ": epi is f32, b16, res, silu or hcfin");
      if (x.epi == "hcfin" && (x.N % 1024 != 0 || x.ns < x.N))
        throw std::runtime_error("--lin " + l + ": hcfin is one launch over N = 4 x hidden");
      lins.push_back(x);
    }
    const std::vector<std::string> arms = split(arms_s, ',');

    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    l0::Context ctx(0);
    std::printf("# probe_i8_tile: pf_gemm_i8 tiles, plain epilogue, words against %s\n", arms[0].c_str());
    std::printf("# ZE_AFFINITY_MASK=%s, device %s, %d rounds\n\n", mask ? mask : "(unset)", ctx.name().c_str(), rounds);
    runtime::prefill::Context cx(ctx);
    runtime::prefill::KernelCache kc(ctx);
    l0::Mem ts(ctx, l0::MemKind::Host, 64);
    uint64_t* stamp = ts.as<uint64_t>();
    std::mt19937 rng(7);

    std::printf("| linear | epi | K | N | slab | rows |");
    for (const std::string& a : arms) std::printf(" %s ms |", a.c_str());
    for (size_t j = 1; j < arms.size(); ++j) std::printf(" %s / %s |", arms[j].c_str(), arms[0].c_str());
    std::printf(" words |\n|---|---|---:|---:|---:|---:|");
    for (size_t j = 0; j < 2 * arms.size() - 1; ++j) std::printf("---:|");
    std::printf("---|\n");

    for (const Lin& L : lins) {
      // the slabs: [n0, n0 + wn) launched at wn columns (the last one at pad256 of what is left)
      std::vector<std::pair<uint32_t, uint32_t>> slabs;
      for (uint32_t n0 = 0; n0 < L.N; n0 += L.ns) {
        const uint32_t left = L.N - n0;
        slabs.push_back({n0, left >= L.ns ? L.ns : (left + 255) / 256 * 256});
      }
      const uint32_t Np = slabs.back().first + slabs.back().second;   // the columns launched
      std::vector<uint32_t> w(size_t(L.K / 4) * Np), x(size_t(max_m) * L.K / 4);
      for (uint32_t& v : w) v = rng();
      for (uint32_t& v : x) v = rng();
      std::vector<float> ws(Np), xs(max_m);
      std::uniform_real_distribution<float> u(0.001f, 0.01f);
      for (float& v : ws) v = u(rng);
      for (float& v : xs) v = u(rng);
      l0::Mem w8(ctx, l0::MemKind::Device, w.size() * 4), xq(ctx, l0::MemKind::Device, x.size() * 4),
          wsd(ctx, l0::MemKind::Device, ws.size() * 4), xsd(ctx, l0::MemKind::Device, xs.size() * 4),
          C(ctx, l0::MemKind::Device, size_t(max_m) * Np * 4);
      {
        l0::CmdList c = l0::CmdList::immediate(ctx);
        c.copy(w8.ptr(), w.data(), w.size() * 4);
        c.copy(xq.ptr(), x.data(), x.size() * 4);
        c.copy(wsd.ptr(), ws.data(), ws.size() * 4);
        c.copy(xsd.ptr(), xs.data(), xs.size() * 4);
      }
      // the out's pitch in its own elements, its bytes a row, its address at column n0
      const bool silu = L.epi == "silu", f32 = L.epi == "f32", hcfin = L.epi == "hcfin";
      const uint32_t ldc = silu ? Np / 2 : hcfin ? Np / 4 : Np;
      const size_t row_bytes = size_t(ldc) * (f32 ? 4 : 2);
      const std::string suffix = L.epi == "b16" ? "_B16" : L.epi == "res" ? "_RES" : silu ? "_SILU"
                                 : hcfin ? "_HCFIN_D" + std::to_string(Np / 4) : "";
      const uint16_t* sig = silu || hcfin ? kc.silu_table(cx) : nullptr;
      // hcfin: x's four streams, bf16 [max_m][N]
      l0::Mem xn(ctx, l0::MemKind::Device, hcfin ? size_t(max_m) * Np * 2 : 4);
      std::unique_ptr<l0::Mem> P;   // split-K arms' int32 partials
      if (hcfin) {
        std::vector<uint16_t> h(size_t(max_m) * Np);
        std::uniform_real_distribution<float> g(-1.0f, 1.0f);
        for (uint16_t& v : h) {
          const float f = g(rng);
          uint32_t b;
          std::memcpy(&b, &f, 4);
          v = uint16_t(b >> 16);
        }
        l0::CmdList c = l0::CmdList::immediate(ctx);
        c.copy(xn.ptr(), h.data(), h.size() * 2);
      }
      auto run = [&](const std::string& arm_s, uint32_t M) {
        const size_t colon = arm_s.find(':');
        const std::string arm = arm_s.substr(0, colon);
        const uint32_t S = colon == std::string::npos ? 0 : uint32_t(std::atoi(arm_s.c_str() + colon + 1));
        if (S != 0 && !f32) throw std::runtime_error("arm " + arm_s + ": split-K has the plain epilogue only");
        l0::Kernel& k = kc(arm + suffix, "pf_gemm_i8");
        const uint32_t wgm = hcfin || arm.find("_M128") != std::string::npos ? 128 : 256;
        if (S != 0 && (!P || P->size() < size_t(S) * M * Np * 4))
          P = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(S) * M * Np * 4);
        cx.timestamp(stamp);
        for (const auto& [n0, wn] : slabs) {
          void* c = f32 ? static_cast<void*>(C.as<float>() + n0)
                        : static_cast<void*>(C.as<uint16_t>() + (silu ? n0 / 2 : n0));
          if (S != 0) {
            cx.launch(k, M / wgm, wn / 256, S,
                      {PtrArg(xq.ptr()), PtrArg(xsd.ptr()), PtrArg(w8.as<uint8_t>() + size_t(L.K) * n0),
                       PtrArg(wsd.as<float>() + n0), PtrArg(P->ptr()), arg_val(M), arg_val(L.K), arg_val(wn),
                       arg_val(L.K / 2), arg_val(wn), arg_val(wn)});
            cx.launch(kc("pf_gemm_i8_skred", "pf_gemm_i8_skred"), wn / 256, M, 1,
                      {PtrArg(P->ptr()), PtrArg(xsd.ptr()), PtrArg(wsd.as<float>() + n0), PtrArg(c), arg_val(M),
                       arg_val(wn), arg_val(ldc), arg_val(S)});
          } else if (hcfin)
            cx.launch(k, M / wgm, wn / 256, 1,
                      {PtrArg(xq.ptr()), PtrArg(xsd.ptr()), PtrArg(w8.ptr()), PtrArg(wsd.ptr()), PtrArg(C.ptr()),
                       arg_val(M), arg_val(L.K), arg_val(wn), arg_val(L.K / 2), arg_val(wn), arg_val(ldc),
                       PtrArg(xn.ptr()), PtrArg(sig), PtrArg(xn.ptr()), PtrArg(nullptr)});
          else if (silu)
            cx.launch(k, M / wgm, wn / 256, 1,
                      {PtrArg(xq.ptr()), PtrArg(xsd.ptr()), PtrArg(w8.as<uint8_t>() + size_t(L.K) * n0),
                       PtrArg(wsd.as<float>() + n0), PtrArg(c), arg_val(M), arg_val(L.K), arg_val(wn),
                       arg_val(L.K / 2), arg_val(wn), arg_val(ldc), PtrArg(sig)});
          else
            cx.launch(k, M / wgm, wn / 256, 1,
                      {PtrArg(xq.ptr()), PtrArg(xsd.ptr()), PtrArg(w8.as<uint8_t>() + size_t(L.K) * n0),
                       PtrArg(wsd.as<float>() + n0), PtrArg(c), arg_val(M), arg_val(L.K), arg_val(wn),
                       arg_val(L.K / 2), arg_val(wn), arg_val(ldc)});
        }
        cx.timestamp(stamp + 1);
        cx.wait();
        return cx.timestamp_ms(stamp[0], stamp[1]);
      };
      for (uint32_t M : rows) {
        // words: every arm's whole output against the first arm's
        const size_t words = size_t(M) * row_bytes / 4;
        std::vector<uint32_t> ref(words), got(words);
        std::vector<size_t> diff(arms.size(), 0);
        l0::CmdList c = l0::CmdList::immediate(ctx);
        for (size_t j = 0; j < arms.size(); ++j) {
          c.fill(C.ptr(), 0x3f803f80u, words * 4);   // bf16 1.0: the residual the res epilogue folds into
          run(arms[j], M);
          c.copy(j == 0 ? ref.data() : got.data(), C.ptr(), words * 4);
          if (j > 0)
            for (size_t i = 0; i < ref.size(); ++i) diff[j] += ref[i] != got[i];
        }
        std::vector<std::vector<double>> t(arms.size());
        for (int r = 0; r < rounds; ++r)
          for (size_t j = 0; j < arms.size(); ++j) {
            const size_t i = (j + size_t(r)) % arms.size();
            t[i].push_back(run(arms[i], M));
          }
        std::printf("| %s | %s | %u | %u | %u | %u |", L.name.c_str(), L.epi.c_str(), L.K, L.N, L.ns, M);
        std::vector<double> med;
        for (size_t j = 0; j < arms.size(); ++j) {
          med.push_back(median(t[j]));
          std::printf(" %.3f |", med.back());
        }
        for (size_t j = 1; j < arms.size(); ++j) std::printf(" %.3f |", med[j] / med[0]);
        bool same = true;
        for (size_t j = 1; j < arms.size(); ++j) same = same && diff[j] == 0;
        if (same) {
          std::printf(" equal |\n");
        } else {
          std::printf(" DIFFER");
          for (size_t j = 1; j < arms.size(); ++j) std::printf(" %zu", diff[j]);
          std::printf(" |\n");
        }
        std::fflush(stdout);
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "probe_i8_tile FAILED: %s\n", e.what());
    return 2;
  }
}
