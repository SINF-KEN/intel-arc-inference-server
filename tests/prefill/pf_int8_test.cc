// pf_int8 kernels vs CPU mirrors of their arithmetic, BIT-EXACT.
// The int8 prompt pass's operands from fp32 (runtime/prefill/fp32_operands.h): the SiLU epilogue's fp32 rows
// (pf_gemm_i8[_M128]_SILU_F32) are bf16(silu) x bf16(up) unrounded, each rounding to the bf16 form's word, at a slab
// offset inside a wider row (the walk's second slab: the columns before it untouched); pf_quant_had_K<K>_F32 over
// random fp32 rows is tests/kernels/rotq_ref.h's dense_row. `--time-f32`: gate||up's SiLU slabs + down's quantiser,
// bf16 rows against fp32 rows, at Qwen3.8's one-card and tp-card widths (A B / B A, medians of 15 pairs).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <tuple>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/int4.h"
#include "common/repack.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "pf_harness.h"
#include "rotq_ref.h"
#include "runtime/prefill/int8_signs.h"

namespace {
int8_t sat_rte(float v) {
  const float r = std::nearbyint(v);
  return int8_t(std::fmax(-128.0f, std::fmin(127.0f, r)));
}

uint32_t rotated_k(uint32_t K) { return (K + 1023) / 1024 * 1024; }

// Canonical Sylvester FWHT per rotation block, stages ascending, unnormalised.
void fwht_blocks(std::vector<float>& r) {
  constexpr uint32_t block = 1024;
  for (size_t b = 0; b < r.size(); b += block)
    for (uint32_t h = 1; h < block; h <<= 1)
      for (uint32_t i = 0; i < block; i += 2 * h)
        for (uint32_t j = i; j < i + h; ++j) {
          const float a = r[b + j], c = r[b + j + h];
          r[b + j] = a + c;
          r[b + j + h] = a - c;
        }
}

void quant_case(pf_harness::Dev& d, uint32_t K, uint32_t rows) {
  const std::vector<uint16_t> x = pf_harness::random_bf16(size_t(rows) * K, 11 + K, -4.0f, 4.0f);
  const std::vector<float> sgn = runtime::prefill::int8_signs(rotated_k(K));
  l0::Mem dx = pf_harness::upload(d.ctx, d.imm, x);
  l0::Mem ds = pf_harness::upload(d.ctx, d.imm, sgn);
  l0::Mem dq(d.ctx, l0::MemKind::Device, size_t(rows) * rotated_k(K));
  l0::Mem dsc(d.ctx, l0::MemKind::Device, size_t(rows) * 4);
  l0::Module mod(d.ctx, kernels::path(kernels::pf_quant_had_variant(K)));
  l0::Kernel k = mod.kernel("pf_quant_had");
  k.group_size(16 * (rotated_k(K) / 1024));
  k.arg_ptr(0, dx.ptr());
  k.arg_ptr(1, ds.ptr());
  k.arg_ptr(2, dq.ptr());
  k.arg_ptr(3, dsc.ptr());
  k.arg(4, K);   // ldx
  d.run(k, rows, 1);
  std::vector<int8_t> q(size_t(rows) * rotated_k(K));
  std::vector<float> sc(rows);
  pf_harness::download(d.imm, q, dq);
  pf_harness::download(d.imm, sc, dsc);
  size_t bad = 0;
  std::vector<float> r(rotated_k(K));
  for (uint32_t m = 0; m < rows; ++m) {
    for (uint32_t kk = 0; kk < rotated_k(K); ++kk)
      r[kk] = kk < K ? common::bf16_to_f32(x[size_t(m) * K + kk]) * sgn[kk] : 0.0f;
    fwht_blocks(r);
    float amax = 0.0f;
    for (float& v : r) { v *= (1.0f / 32.0f); amax = std::fmax(amax, std::fabs(v)); }
    const float scale = amax / 127.0f;
    const float iv = scale == 0.0f ? 0.0f : 1.0f / scale;
    bad += (scale != sc[m]);
    for (uint32_t kk = 0; kk < rotated_k(K); ++kk)
      bad += (sat_rte(r[kk] * iv) != q[size_t(m) * rotated_k(K) + kk]);
  }
  std::printf("pf_quant_had K=%u rows=%u: %zu mismatches\n", K, rows, bad);
  CHECK(bad == 0);
}

// W R_K per column on the CPU: dequant (q - 8) * s, signs, normalised block FWHT.
std::vector<float> rotated_column(const common::Int4Gptq& w, uint32_t n, const std::vector<float>& sgn) {
  std::vector<float> col(rotated_k(w.K));
  for (uint32_t k = 0; k < w.K; ++k) {
    const uint32_t word = w.qweight[size_t(k / 8) * w.N + n];
    const float s = common::f16_to_f32(w.scales[size_t(k / 64) * w.N + n]);
    col[k] = (float(int((word >> (4 * (k % 8))) & 0xFu) - 8) * s) * sgn[k];
  }
  fwht_blocks(col);
  for (float& v : col) v *= (1.0f / 32.0f);
  return col;
}

void requant_case(pf_harness::Dev& d, uint32_t K, uint32_t N, uint32_t layout) {
  const common::Int4Gptq w = common::Int4Gptq::random(K, N, 23 + K + N);
  const std::vector<float> sgn = runtime::prefill::int8_signs(rotated_k(K));
  std::vector<float> inv(N);
  std::vector<std::vector<float>> cols(N);
  for (uint32_t n = 0; n < N; ++n) {
    cols[n] = rotated_column(w, n, sgn);
    float amax = 0.0f;
    for (float v : cols[n]) amax = std::fmax(amax, std::fabs(v));
    inv[n] = 1.0f / (amax > 0.0f ? amax / 127.0f : 1.0f);
  }
  const std::vector<uint32_t> words = layout == 0 ? w.qweight : w.tiled();
  l0::Mem dw = pf_harness::upload(d.ctx, d.imm, words);
  l0::Mem dsc = pf_harness::upload(d.ctx, d.imm, w.scales);
  l0::Mem dbits = pf_harness::upload(d.ctx, d.imm, runtime::prefill::int8_sign_bits(rotated_k(K)));
  l0::Mem dinv = pf_harness::upload(d.ctx, d.imm, inv);
  l0::Mem dout(d.ctx, l0::MemKind::Device, size_t(rotated_k(K)) * N);
  l0::Module mod(d.ctx, kernels::path(kernels::pf_requant_rot_variant(layout, K != rotated_k(K))));
  l0::Kernel k = mod.kernel("pf_requant_rot");
  k.group_size(256);
  k.arg_ptr(0, dw.ptr());
  k.arg_ptr(1, layout == 0 ? dsc.ptr() : nullptr);
  k.arg_ptr(2, dbits.ptr());
  k.arg_ptr(3, dinv.ptr());
  k.arg_ptr(4, dout.ptr());
  k.arg(5, 0u);   // n0
  k.arg(6, N);    // Nfull
  k.arg(7, K);
  k.arg(8, N);    // ldo
  d.run(k, N / 16, rotated_k(K) / 1024);
  std::vector<uint32_t> got(size_t(rotated_k(K) / 4) * N);
  pf_harness::download(d.imm, got, dout);
  size_t bad = 0;
  for (uint32_t n = 0; n < N; ++n)
    for (uint32_t kk = 0; kk < rotated_k(K); ++kk) {
      const int8_t want = sat_rte(cols[n][kk] * inv[n]);
      const int8_t have = int8_t((got[size_t(kk / 4) * N + n] >> (8 * (kk % 4))) & 0xFFu);
      bad += (want != have);
    }
  std::printf("pf_requant_rot K=%u N=%u L%u: %zu mismatches\n", K, N, layout, bad);
  CHECK(bad == 0);
}

void colmax_case(pf_harness::Dev& d, uint32_t K, uint32_t N, uint32_t layout) {
  common::Int4Gptq w = common::Int4Gptq::random(K, N, 31 + K + N);
  for (uint32_t r = 0; r < K / 8; ++r) {
    w.qweight[size_t(r) * N + 5] = 0x88888888u;   // q - 8 == 0 everywhere: an all-zero column
    w.qweight[size_t(r) * N + 7] = 0x00000000u;   // q - 8 == -8 everywhere: negative-heavy
  }
  const std::vector<float> sgn = runtime::prefill::int8_signs(rotated_k(K));
  const std::vector<uint32_t> words = layout == 0 ? w.qweight : w.tiled();
  l0::Mem dw = pf_harness::upload(d.ctx, d.imm, words);
  l0::Mem dsc = pf_harness::upload(d.ctx, d.imm, w.scales);
  l0::Mem dbits = pf_harness::upload(d.ctx, d.imm, runtime::prefill::int8_sign_bits(rotated_k(K)));
  l0::Mem dmax = pf_harness::upload(d.ctx, d.imm, std::vector<uint32_t>(N, 0u));
  l0::Module mod(d.ctx, kernels::path(kernels::pf_requant_rot_variant(layout, K != rotated_k(K))));
  l0::Kernel k = mod.kernel("pf_colmax_rot");
  k.group_size(256);
  k.arg_ptr(0, dw.ptr());
  k.arg_ptr(1, layout == 0 ? dsc.ptr() : nullptr);
  k.arg_ptr(2, dbits.ptr());
  k.arg_ptr(3, dmax.ptr());
  k.arg(4, 0u);
  k.arg(5, N);
  k.arg(6, K);
  d.run(k, N / 16, rotated_k(K) / 1024);
  std::vector<uint32_t> got(N);
  pf_harness::download(d.imm, got, dmax);
  size_t bad = 0;
  for (uint32_t n = 0; n < N; ++n) {
    const std::vector<float> col = rotated_column(w, n, sgn);
    float amax = 0.0f;
    for (float v : col) amax = std::fmax(amax, std::fabs(v));
    uint32_t want;
    std::memcpy(&want, &amax, 4);
    bad += (want != got[n]);
  }
  CHECK(got[5] == 0u);
  std::printf("pf_colmax_rot K=%u N=%u L%u: %zu mismatches (zero column max %u)\n", K, N, layout, bad,
              got[5]);
  CHECK(bad == 0);
}

uint16_t rne_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += ((u >> 16) & 1u) + 0x7FFFu;
  return uint16_t(u >> 16);
}
float bf16f(uint16_t h) { return common::bf16_to_f32(h); }
float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

// One pf_gemm_i8 launch: grid (M / 256, N / kPfGemmI8WgN), WG 512. `C` is fp32 [M][ldc],
// or for the SiLU build bf16 x [M][ldc] (ldc = ldx).
void run_gemm(pf_harness::Dev& d, bool silu, const l0::Mem& xq, const l0::Mem& xs,
              const l0::Mem& w8, const l0::Mem& ws, const l0::Mem& C, uint32_t M, uint32_t K,
              uint32_t N, uint32_t ldc) {
  l0::Module mod(d.ctx, kernels::path(kernels::pf_gemm_i8_variant(silu)));
  l0::Kernel k = mod.kernel("pf_gemm_i8");
  k.group_size(512);
  k.arg_ptr(0, xq.ptr());
  k.arg_ptr(1, xs.ptr());
  k.arg_ptr(2, w8.ptr());
  k.arg_ptr(3, ws.ptr());
  k.arg_ptr(4, C.ptr());
  k.arg(5, M);
  k.arg(6, K);
  k.arg(7, N);
  k.arg(8, K / 2);   // ldxq, in int8 pairs
  k.arg(9, N);       // ldb
  k.arg(10, ldc);
  if (silu) k.arg_ptr(11, d.sig());
  d.run(k, M / 256, N / kernels::kPfGemmI8WgN);
}

// The exact int32 accumulators: acc[m][n] = sum_k x[m][k] w[k][n], w read out of
// the VNNI-4 dwords (byte b of dword [k/4][n] is k = 4 (k/4) + b).
std::vector<int32_t> acc_ref(const std::vector<int8_t>& x, const std::vector<uint32_t>& w8,
                             uint32_t M, uint32_t K, uint32_t N) {
  std::vector<int8_t> wt(size_t(N) * K);
  for (uint32_t k = 0; k < K; ++k)
    for (uint32_t n = 0; n < N; ++n)
      wt[size_t(n) * K + k] = int8_t((w8[size_t(k / 4) * N + n] >> (8 * (k % 4))) & 0xFFu);
  std::vector<int32_t> acc(size_t(M) * N);
  for (uint32_t m = 0; m < M; ++m) {
    const int8_t* xr = x.data() + size_t(m) * K;
    for (uint32_t n = 0; n < N; ++n) {
      const int8_t* wr = wt.data() + size_t(n) * K;
      int32_t s = 0;
      for (uint32_t k = 0; k < K; ++k) s += int32_t(xr[k]) * int32_t(wr[k]);
      acc[size_t(m) * N + n] = s;
    }
  }
  return acc;
}

struct GemmOperands {
  std::vector<int8_t> x;
  std::vector<uint32_t> w8;
  std::vector<float> xs, ws;
};

GemmOperands random_operands(uint32_t K, uint32_t N, uint32_t M, uint32_t seed) {
  std::mt19937 rng(seed);
  GemmOperands o;
  o.x.resize(size_t(M) * K);
  for (int8_t& v : o.x) v = int8_t(uint8_t(rng() & 0xFFu));
  o.w8.resize(size_t(K / 4) * N);
  for (uint32_t& v : o.w8) v = rng();
  std::uniform_real_distribution<float> sd(0.001f, 0.05f);
  o.xs.resize(M);
  for (float& v : o.xs) v = sd(rng);
  o.ws.resize(N);
  for (float& v : o.ws) v = sd(rng);
  return o;
}

void gemm_case(pf_harness::Dev& d, uint32_t K, uint32_t N, uint32_t M) {
  const GemmOperands o = random_operands(K, N, M, 41 + K + N + M);
  l0::Mem dx = pf_harness::upload(d.ctx, d.imm, o.x);
  l0::Mem dw = pf_harness::upload(d.ctx, d.imm, o.w8);
  l0::Mem dxs = pf_harness::upload(d.ctx, d.imm, o.xs);
  l0::Mem dws = pf_harness::upload(d.ctx, d.imm, o.ws);
  l0::Mem dc(d.ctx, l0::MemKind::Device, size_t(M) * N * 4);
  run_gemm(d, false, dx, dxs, dw, dws, dc, M, K, N, N);
  std::vector<float> got(size_t(M) * N);
  pf_harness::download(d.imm, got, dc);
  const std::vector<int32_t> acc = acc_ref(o.x, o.w8, M, K, N);
  size_t bad = 0;
  for (uint32_t m = 0; m < M; ++m)
    for (uint32_t n = 0; n < N; ++n) {
      const float want = float(acc[size_t(m) * N + n]) * (o.ws[n] * o.xs[m]);
      bad += std::memcmp(&want, &got[size_t(m) * N + n], 4) != 0;
    }
  std::printf("pf_gemm_i8 K=%u N=%u M=%u: %zu mismatches\n", K, N, M, bad);
  CHECK(bad == 0);
}

void silu_case(pf_harness::Dev& d, uint32_t K, uint32_t N, uint32_t M) {
  const GemmOperands o = random_operands(K, N, M, 43 + K + N + M);
  l0::Mem dx = pf_harness::upload(d.ctx, d.imm, o.x);
  l0::Mem dw = pf_harness::upload(d.ctx, d.imm, o.w8);
  l0::Mem dxs = pf_harness::upload(d.ctx, d.imm, o.xs);
  l0::Mem dws = pf_harness::upload(d.ctx, d.imm, o.ws);
  const uint32_t ldx = N / 2;
  l0::Mem dout(d.ctx, l0::MemKind::Device, size_t(M) * ldx * 2);
  run_gemm(d, true, dx, dxs, dw, dws, dout, M, K, N, ldx);
  std::vector<uint16_t> got(size_t(M) * ldx);
  pf_harness::download(d.imm, got, dout);
  const std::vector<int32_t> acc = acc_ref(o.x, o.w8, M, K, N);
  size_t bad = 0;
  for (uint32_t m = 0; m < M; ++m)
    for (uint32_t n = 0; n < N; ++n) {
      if ((n / 16) % 2 != 0) continue;   // gate columns; up is n + 16
      const float g = float(acc[size_t(m) * N + n]) * (o.ws[n] * o.xs[m]);
      const float u = float(acc[size_t(m) * N + n + 16]) * (o.ws[n + 16] * o.xs[m]);
      const uint16_t want = rne_bf16(bf16f(rne_bf16(silu_f32(bf16f(rne_bf16(g))))) * bf16f(rne_bf16(u)));
      bad += (want != got[size_t(m) * ldx + (n / 32) * 16 + n % 16]);
    }
  std::printf("pf_gemm_i8_SILU K=%u N=%u M=%u: %zu mismatches\n", K, N, M, bad);
  CHECK(bad == 0);
}

// pf_gemm_i8_RES folds each scaled sum into a bf16 residual in place - rne(f32(r) + f32(rne(0.0f + out)))
// - at the logical M (the grid covers pad256(M)), into columns [1024, 1024 + N) of a 2048-wide residual: those
// columns of rows < M folded, every other word untouched.
void resid_case(pf_harness::Dev& d, uint32_t K, uint32_t N, uint32_t M) {
  constexpr uint32_t kW = 2048, kOff = 1024;
  const uint32_t Mp = (M + 255) / 256 * 256;
  const GemmOperands o = random_operands(K, N, Mp, 47 + K + N + M);
  std::mt19937 rng(53 + M);
  std::vector<uint16_t> r0(size_t(Mp) * kW);
  for (uint16_t& v : r0) v = uint16_t(0x3F80u | (rng() & 0x007Fu)) ^ uint16_t((rng() & 1u) << 15);
  l0::Mem dx = pf_harness::upload(d.ctx, d.imm, o.x);
  l0::Mem dw = pf_harness::upload(d.ctx, d.imm, o.w8);
  l0::Mem dxs = pf_harness::upload(d.ctx, d.imm, o.xs);
  l0::Mem dws = pf_harness::upload(d.ctx, d.imm, o.ws);
  l0::Mem dr = pf_harness::upload(d.ctx, d.imm, r0);
  l0::Module mod(d.ctx, kernels::path(kernels::pf_gemm_i8_variant(false, true)));
  l0::Kernel k = mod.kernel("pf_gemm_i8");
  k.group_size(512);
  k.arg_ptr(0, dx.ptr());
  k.arg_ptr(1, dxs.ptr());
  k.arg_ptr(2, dw.ptr());
  k.arg_ptr(3, dws.ptr());
  k.arg_ptr(4, static_cast<uint16_t*>(dr.ptr()) + kOff);
  k.arg(5, M);
  k.arg(6, K);
  k.arg(7, N);
  k.arg(8, K / 2);
  k.arg(9, N);
  k.arg(10, kW);
  d.run(k, Mp / 256, N / kernels::kPfGemmI8WgN);
  std::vector<uint16_t> got(r0.size());
  pf_harness::download(d.imm, got, dr);
  const std::vector<int32_t> acc = acc_ref(o.x, o.w8, Mp, K, N);
  size_t bad = 0;
  for (uint32_t m = 0; m < Mp; ++m)
    for (uint32_t n = 0; n < kW; ++n) {
      const size_t i = size_t(m) * kW + n;
      uint16_t want = r0[i];
      if (m < M && n >= kOff && n < kOff + N) {
        const float out = float(acc[size_t(m) * N + n - kOff]) * (o.ws[n - kOff] * o.xs[m]);
        want = rne_bf16(bf16f(r0[i]) + bf16f(rne_bf16(0.0f + out)));
      }
      bad += want != got[i];
    }
  std::printf("pf_gemm_i8_RES K=%u N=%u M=%u: %zu mismatches\n", K, N, M, bad);
  CHECK(bad == 0);
}

// The whole h8 path on one layout-0 weight: pf_quant_had, pf_colmax_rot (host
// finish), pf_requant_rot, pf_gemm_i8. Rows [real, M) of x are padding.
std::vector<float> h8_run(pf_harness::Dev& d, const common::Int4Gptq& w,
                          const std::vector<uint16_t>& x, uint32_t M) {
  const uint32_t K = w.K, N = w.N;
  l0::Mem dx = pf_harness::upload(d.ctx, d.imm, x);
  l0::Mem dsg = pf_harness::upload(d.ctx, d.imm, runtime::prefill::int8_signs(rotated_k(K)));
  l0::Mem dbits = pf_harness::upload(d.ctx, d.imm, runtime::prefill::int8_sign_bits(rotated_k(K)));
  l0::Mem dqw = pf_harness::upload(d.ctx, d.imm, w.qweight);
  l0::Mem dsc = pf_harness::upload(d.ctx, d.imm, w.scales);
  l0::Mem dxq(d.ctx, l0::MemKind::Device, size_t(M) * rotated_k(K));
  l0::Mem dxs(d.ctx, l0::MemKind::Device, size_t(M) * 4);
  {
    l0::Module mod(d.ctx, kernels::path(kernels::pf_quant_had_variant(K)));
    l0::Kernel k = mod.kernel("pf_quant_had");
    k.group_size(16 * (rotated_k(K) / 1024));
    k.arg_ptr(0, dx.ptr());
    k.arg_ptr(1, dsg.ptr());
    k.arg_ptr(2, dxq.ptr());
    k.arg_ptr(3, dxs.ptr());
    k.arg(4, K);
    d.run(k, M, 1);
  }
  l0::Module rmod(d.ctx, kernels::path(kernels::pf_requant_rot_variant(0, K != rotated_k(K))));
  l0::Mem dmax = pf_harness::upload(d.ctx, d.imm, std::vector<uint32_t>(N, 0u));
  {
    l0::Kernel k = rmod.kernel("pf_colmax_rot");
    k.group_size(256);
    k.arg_ptr(0, dqw.ptr());
    k.arg_ptr(1, dsc.ptr());
    k.arg_ptr(2, dbits.ptr());
    k.arg_ptr(3, dmax.ptr());
    k.arg(4, 0u);
    k.arg(5, N);
    k.arg(6, K);
    d.run(k, N / 16, rotated_k(K) / 1024);
  }
  std::vector<uint32_t> mx(N);
  pf_harness::download(d.imm, mx, dmax);
  std::vector<float> ws(N), inv(N);
  for (uint32_t n = 0; n < N; ++n) {
    float m;
    std::memcpy(&m, &mx[n], 4);
    ws[n] = m > 0.0f ? m / 127.0f : 1.0f;
    inv[n] = 1.0f / ws[n];
  }
  l0::Mem dws = pf_harness::upload(d.ctx, d.imm, ws);
  l0::Mem dinv = pf_harness::upload(d.ctx, d.imm, inv);
  l0::Mem dw8(d.ctx, l0::MemKind::Device, size_t(rotated_k(K)) * N);
  {
    l0::Kernel k = rmod.kernel("pf_requant_rot");
    k.group_size(256);
    k.arg_ptr(0, dqw.ptr());
    k.arg_ptr(1, dsc.ptr());
    k.arg_ptr(2, dbits.ptr());
    k.arg_ptr(3, dinv.ptr());
    k.arg_ptr(4, dw8.ptr());
    k.arg(5, 0u);
    k.arg(6, N);
    k.arg(7, K);
    k.arg(8, N);
    d.run(k, N / 16, rotated_k(K) / 1024);
  }
  l0::Mem dc(d.ctx, l0::MemKind::Device, size_t(M) * N * 4);
  run_gemm(d, false, dxq, dxs, dw8, dws, dc, M, rotated_k(K), N, N);
  std::vector<float> c(size_t(M) * N);
  pf_harness::download(d.imm, c, dc);
  return c;
}

void cross_case(pf_harness::Dev& d, uint32_t K, uint32_t N, uint32_t M, uint32_t real) {
  const common::Int4Gptq w = common::Int4Gptq::random(K, N, 53 + K + N);
  std::vector<uint16_t> x = pf_harness::random_bf16(size_t(M) * K, 59 + K, -1.0f, 1.0f);
  std::vector<uint16_t> xz = x;
  for (size_t i = size_t(real) * K; i < x.size(); ++i) {
    x[i] = 0x7FC0u;   // NaN bf16: stale padding at its worst
    xz[i] = 0u;
  }
  const std::vector<float> got = h8_run(d, w, x, M);
  const std::vector<float> got_z = h8_run(d, w, xz, M);
  // fp32 x W^T from the dequantised int4, accumulated in double.
  std::vector<float> wt(size_t(N) * K);
  for (uint32_t k = 0; k < K; ++k)
    for (uint32_t n = 0; n < N; ++n) wt[size_t(n) * K + k] = w.at(k, n);
  std::vector<float> xf(size_t(real) * K);
  for (size_t i = 0; i < xf.size(); ++i) xf[i] = common::bf16_to_f32(x[i]);
  double num = 0.0, den = 0.0;
  size_t nan = 0, leak = 0;
  for (uint32_t m = 0; m < real; ++m)
    for (uint32_t n = 0; n < N; ++n) {
      double ref = 0.0;
      const float* xr = xf.data() + size_t(m) * K;
      const float* wr = wt.data() + size_t(n) * K;
      for (uint32_t k = 0; k < K; ++k) ref += double(xr[k]) * double(wr[k]);
      const float g = got[size_t(m) * N + n];
      nan += std::isnan(g) ? 1 : 0;
      leak += std::memcmp(&g, &got_z[size_t(m) * N + n], 4) != 0;
      num += (double(g) - ref) * (double(g) - ref);
      den += ref * ref;
    }
  const double rel = std::sqrt(num / den);
  std::printf("h8 cross K=%u N=%u M=%u (rows %u..%u padding): rel L2 %.4f %%, %zu NaN, %zu words "
              "differ NaN vs zero padding\n",
              K, N, M, real, M - 1, 100.0 * rel, nan, leak);
  CHECK(nan == 0);
  CHECK(leak == 0);
  CHECK(rel <= 0.03);
  std::printf("h8 cross: PASS, padding isolated\n");
}
// One SiLU GEMM launch of binary `v` (pf_gemm_i8[_M128]_SILU[_F32]): grid (M / wgm, N / kPfGemmI8WgN), C at pitch ldc
// (bf16 or fp32 elements).
void silu_launch(pf_harness::Dev& d, l0::Kernel& k, uint32_t wgm, const l0::Mem& xq, const l0::Mem& xs,
                 const void* w8, const void* ws, void* C, uint32_t M, uint32_t K, uint32_t N, uint32_t ldc) {
  k.group_size(wgm == 128 ? 256 : 512);
  k.arg_ptr(0, xq.ptr());
  k.arg_ptr(1, xs.ptr());
  k.arg_ptr(2, w8);
  k.arg_ptr(3, ws);
  k.arg_ptr(4, C);
  k.arg(5, M);
  k.arg(6, K);
  k.arg(7, N);
  k.arg(8, K / 2);
  k.arg(9, N);
  k.arg(10, ldc);
  k.arg_ptr(11, d.sig());
}

// The SiLU epilogue's fp32 rows (SILU_F32) against its bf16 rows and the CPU product: N gate||up columns written at
// x column `off` of rows `ldc` wide (the columns outside [off, off + N / 2) keep their fill).
void silu_f32_case(pf_harness::Dev& d, uint32_t K, uint32_t N, uint32_t M, uint32_t wgm) {
  const GemmOperands o = random_operands(K, N, M, 61 + K + N + M);
  l0::Mem dx = pf_harness::upload(d.ctx, d.imm, o.x);
  l0::Mem dw = pf_harness::upload(d.ctx, d.imm, o.w8);
  l0::Mem dxs = pf_harness::upload(d.ctx, d.imm, o.xs);
  l0::Mem dws = pf_harness::upload(d.ctx, d.imm, o.ws);
  const uint32_t off = N / 2, ldc = N;   // the second of two slabs
  const std::vector<uint16_t> fill16(size_t(M) * ldc, 0x7FC1u);
  const std::vector<uint32_t> fill32(size_t(M) * ldc, 0x7FC00001u);
  l0::Mem db = pf_harness::upload(d.ctx, d.imm, fill16), df = pf_harness::upload(d.ctx, d.imm, fill32);
  const std::string vb = std::string(wgm == 128 ? "pf_gemm_i8_M128" : "pf_gemm_i8") + "_SILU";
  l0::Module mb(d.ctx, kernels::path(vb)), mf(d.ctx, kernels::path(kernels::fp32_form(vb, true)));
  l0::Kernel kb = mb.kernel("pf_gemm_i8"), kf = mf.kernel("pf_gemm_i8");
  silu_launch(d, kb, wgm, dx, dxs, dw.ptr(), dws.ptr(), static_cast<uint16_t*>(db.ptr()) + off, M, K, N, ldc);
  silu_launch(d, kf, wgm, dx, dxs, dw.ptr(), dws.ptr(), static_cast<float*>(df.ptr()) + off, M, K, N, ldc);
  d.run(kb, M / wgm, N / kernels::kPfGemmI8WgN);
  d.run(kf, M / wgm, N / kernels::kPfGemmI8WgN);
  std::vector<uint16_t> gb(size_t(M) * ldc);
  std::vector<uint32_t> gf(size_t(M) * ldc);
  pf_harness::download(d.imm, gb, db);
  pf_harness::download(d.imm, gf, df);
  const std::vector<int32_t> acc = acc_ref(o.x, o.w8, M, K, N);
  size_t bad = 0, outside = 0;
  for (uint32_t m = 0; m < M; ++m)
    for (uint32_t c = 0; c < ldc; ++c) {
      const size_t i = size_t(m) * ldc + c;
      if (c < off || c >= off + N / 2) {
        outside += gb[i] != 0x7FC1u || gf[i] != 0x7FC00001u;
        continue;
      }
      const uint32_t n = (c - off) / 16 * 32 + (c - off) % 16;   // the gate column; up is n + 16
      const float g = float(acc[size_t(m) * N + n]) * (o.ws[n] * o.xs[m]);
      const float u = float(acc[size_t(m) * N + n + 16]) * (o.ws[n + 16] * o.xs[m]);
      const float want = bf16f(rne_bf16(silu_f32(bf16f(rne_bf16(g))))) * bf16f(rne_bf16(u));
      float got;
      std::memcpy(&got, &gf[i], 4);
      bad += std::memcmp(&want, &got, 4) != 0;
      bad += rne_bf16(got) != gb[i];
    }
  std::printf("pf_gemm_i8%s_SILU_F32 K=%u N=%u M=%u: %zu mismatches (fp32 against the CPU product and the bf16 "
              "form's words), %zu words outside the slab touched\n", wgm == 128 ? "_M128" : "", K, N, M, bad, outside);
  CHECK(bad == 0);
  CHECK(outside == 0);
}

// pf_quant_had's fp32 form over random fp32 rows against rotq_ref::dense_row; the bf16 form over the same rows
// rounded, for the count of words the rounding moves.
void quant_f32_case(pf_harness::Dev& d, uint32_t K, uint32_t rows) {
  std::vector<float> x = pf_harness::random_f32(size_t(rows) * K, 13 + K, 0.0f, 1.5f);
  for (uint32_t m = 0; m < rows; m += 7) x[size_t(m) * K + (m * 131) % K] = 40.0f;   // an outlier now and then
  std::vector<uint16_t> xb(x.size());
  for (size_t i = 0; i < x.size(); ++i) xb[i] = rne_bf16(x[i]);
  const uint32_t Kq = rotated_k(K);
  const std::vector<float> sgn = runtime::prefill::int8_signs(Kq);
  l0::Mem dx = pf_harness::upload(d.ctx, d.imm, x), dxb = pf_harness::upload(d.ctx, d.imm, xb);
  l0::Mem ds = pf_harness::upload(d.ctx, d.imm, sgn);
  l0::Mem dq(d.ctx, l0::MemKind::Device, size_t(rows) * Kq), dq0(d.ctx, l0::MemKind::Device, size_t(rows) * Kq);
  l0::Mem dsc(d.ctx, l0::MemKind::Device, size_t(rows) * 4), dsc0(d.ctx, l0::MemKind::Device, size_t(rows) * 4);
  l0::Module mf(d.ctx, kernels::path(kernels::fp32_form(kernels::pf_quant_had_variant(K), true)));
  l0::Module mb(d.ctx, kernels::path(kernels::pf_quant_had_variant(K)));
  l0::Kernel kf = mf.kernel("pf_quant_had"), kb = mb.kernel("pf_quant_had");
  for (auto [k, src, q, sc] : {std::tuple{&kf, &dx, &dq, &dsc}, std::tuple{&kb, &dxb, &dq0, &dsc0}}) {
    k->group_size(16 * (Kq / 1024));
    k->arg_ptr(0, src->ptr());
    k->arg_ptr(1, ds.ptr());
    k->arg_ptr(2, q->ptr());
    k->arg_ptr(3, sc->ptr());
    k->arg(4, K);
    d.run(*k, rows, 1);
  }
  std::vector<int8_t> q(size_t(rows) * Kq), q0(q.size()), rq(Kq);
  std::vector<float> sc(rows);
  pf_harness::download(d.imm, q, dq);
  pf_harness::download(d.imm, q0, dq0);
  pf_harness::download(d.imm, sc, dsc);
  size_t bad = 0, moved = 0;
  for (uint32_t m = 0; m < rows; ++m) {
    const float s = rotq_ref::dense_row(x.data() + size_t(m) * K, K, Kq, 1024, 1.0f / 32, sgn.data(), rq.data());
    bad += std::memcmp(&s, &sc[m], 4) != 0;
    for (uint32_t k = 0; k < Kq; ++k) bad += rq[k] != q[size_t(m) * Kq + k];
  }
  for (size_t i = 0; i < q.size(); ++i) moved += q[i] != q0[i];
  std::printf("pf_quant_had_F32 K=%u rows=%u: %zu mismatches against rotq_ref; %zu of %zu words moved from the bf16 "
              "rows'\n", K, rows, bad, moved, q.size());
  CHECK(bad == 0);
}

// gate||up's SiLU slabs (the walk's widths: slab_cols) then down's quantiser over M rows: bf16 rows against fp32
// rows, the same int8 operands and slab weights (the requant is the same launch in both and left out).
void time_silu_down(pf_harness::Dev& d, uint32_t K, uint32_t N, uint32_t ns, uint32_t M) {
  const uint32_t I = N / 2, Kd = rotated_k(I);
  const GemmOperands o = random_operands(K, ns, M, 71);
  l0::Mem dx = pf_harness::upload(d.ctx, d.imm, o.x), dxs = pf_harness::upload(d.ctx, d.imm, o.xs);
  l0::Mem dw = pf_harness::upload(d.ctx, d.imm, o.w8);
  l0::Mem dws = pf_harness::upload(d.ctx, d.imm, pf_harness::random_f32(N, 73, 0.02f, 0.005f));
  l0::Mem hb(d.ctx, l0::MemKind::Device, size_t(M) * I * 2), hf(d.ctx, l0::MemKind::Device, size_t(M) * I * 4);
  l0::Mem dsg = pf_harness::upload(d.ctx, d.imm, runtime::prefill::int8_signs(Kd));
  l0::Mem dq(d.ctx, l0::MemKind::Device, size_t(M) * Kd), dsc(d.ctx, l0::MemKind::Device, size_t(M) * 4);
  const uint32_t wgm = kernels::pf_gemm_i8_wg_m(K, N, M);
  const std::string vb = std::string(wgm == 128 ? "pf_gemm_i8_M128" : "pf_gemm_i8") + "_SILU";
  l0::Module mb(d.ctx, kernels::path(vb)), mf(d.ctx, kernels::path(kernels::fp32_form(vb, true)));
  l0::Module qb(d.ctx, kernels::path(kernels::pf_quant_had_variant(I)));
  l0::Module qf(d.ctx, kernels::path(kernels::fp32_form(kernels::pf_quant_had_variant(I), true)));
  std::vector<l0::Kernel> gb, gf;
  for (uint32_t n0 = 0; n0 < N; n0 += ns) {
    const uint32_t wn = std::min(ns, N - n0);
    gb.push_back(mb.kernel("pf_gemm_i8"));
    gf.push_back(mf.kernel("pf_gemm_i8"));
    silu_launch(d, gb.back(), wgm, dx, dxs, dw.ptr(), static_cast<const float*>(dws.ptr()) + n0,
                static_cast<uint16_t*>(hb.ptr()) + n0 / 2, M, K, wn, I);
    silu_launch(d, gf.back(), wgm, dx, dxs, dw.ptr(), static_cast<const float*>(dws.ptr()) + n0,
                static_cast<float*>(hf.ptr()) + n0 / 2, M, K, wn, I);
  }
  l0::Kernel kqb = qb.kernel("pf_quant_had"), kqf = qf.kernel("pf_quant_had");
  for (auto [k, src] : {std::pair{&kqb, &hb}, std::pair{&kqf, &hf}}) {
    k->group_size(16 * (Kd / 1024));
    k->arg_ptr(0, src->ptr());
    k->arg_ptr(1, dsg.ptr());
    k->arg_ptr(2, dq.ptr());
    k->arg_ptr(3, dsc.ptr());
    k->arg(4, I);
  }
  const auto walk = [&](std::vector<l0::Kernel>* g, l0::Kernel* q) {
    return [&, g, q](l0::CmdList& l) {
      for (uint32_t n0 = 0, i = 0; n0 < N; n0 += ns, ++i)
        l.launch((*g)[i], M / wgm, std::min(ns, N - n0) / kernels::kPfGemmI8WgN);
      if (q) l.launch(*q, M, 1);
    };
  };
  const auto a = d.time_pair(walk(&gb, nullptr), walk(&gf, nullptr));
  const auto b = d.time_pair([&](l0::CmdList& l) { l.launch(kqb, M, 1); }, [&](l0::CmdList& l) { l.launch(kqf, M, 1); });
  const auto c = d.time_pair(walk(&gb, &kqb), walk(&gf, &kqf));
  std::printf("time K=%u N=%u slabs %u M=%u (M%u): SiLU %.1f -> _F32 %.1f us (x%.3f); quant K%u %.1f -> _F32 %.1f us "
              "(x%.3f); both %.1f -> %.1f us (x%.3f)\n", K, N, ns, M, wgm, a.a, a.b, a.ratio, I, b.a, b.b, b.ratio,
              c.a, c.b, c.ratio);
}
}  // namespace

int main(int argc, char** argv) {
  pf_harness::Dev d;
  if (argc > 1 && std::string(argv[1]) == "--time-f32") {
    for (uint32_t M : {512u, 4096u, 16384u}) {
      time_silu_down(d, 5120, 34816, 3072, M);   // one card: gate||up's 3072-column slabs, down K 17408
      time_silu_down(d, 5120, 17408, 1024, M);   // a tp card: 1024-column slabs, down K 8704 (9216)
    }
    return 0;
  }
  for (uint32_t K : {8704u, 17408u}) quant_f32_case(d, K, 64);
  for (uint32_t K : {2048u, 2560u})   // the Qwen4-MoE and Flash-Next mixers' operands, where their sets are built
    if (std::ifstream(kernels::path(kernels::fp32_form(kernels::pf_quant_had_variant(K), true))).good())
      quant_f32_case(d, K, 64);
  for (uint32_t wgm : {256u, 128u}) {
    silu_f32_case(d, 5120, 1024, 256, wgm);
    silu_f32_case(d, 5120, 3072, 512, wgm);
  }
  for (uint32_t K : {3072u, 5120u, 6144u, 8704u, 17408u}) quant_case(d, K, 64);
  for (uint32_t layout : {0u, 1u}) {
    requant_case(d, 8704, 1024, layout);
    colmax_case(d, 8704, 1024, layout);
  }
  cross_case(d, 8704, 1024, 256, 200);
  requant_case(d, 5120, 1024, 0);
  requant_case(d, 5120, 1024, 1);
  requant_case(d, 6144, 1024, 0);
  requant_case(d, 17408, 1024, 0);
  colmax_case(d, 5120, 1024, 0);
  colmax_case(d, 5120, 1024, 1);
  colmax_case(d, 17408, 1024, 0);
  gemm_case(d, 5120, 1024, 256);
  gemm_case(d, 17408, 1024, 512);
  silu_case(d, 5120, 1024, 256);
  resid_case(d, 6144, 1024, 512);
  resid_case(d, 17408, 1024, 300);
  cross_case(d, 5120, 1024, 256, 200);
  std::printf("pf_int8_test: PASS\n");
  return 0;
}
