#pragma once
// CPU twins of LFM3's prompt-pass kernels (d1-Omni-2B's text model) - the same op chains in the same orders as
// src/kernels/lfm3/lfm3_conv.cl and kol_prep.cl's LFM3 builds; edit the two together. The model's chains are
// tools/oracle/d1_ref.py's (`D1Text`), op for op, but for the short convolution: the twin is the GPU form LFM3 serves
// with (transformers' integrations/lfm3.py `_prefill`), d1_ref the CPU form (`F.conv1d`), a last-bit apart.
//
//   norm_finish()   kol_norm_finish at eps 1e-5: rstd from pf_res_fold's chunk sums, x̂ rounded, × the plain w
//   post_add()      kol_post_add at eps 1e-5: the sandwich's post norm of the sub-block's own row, the residual add,
//                   the new residual's chunk sums
//   short_conv()    lfm3_short_conv: B x, the 7 taps oldest first (products rounded to fp32, then added), C x conv
//   attn_prep()     kol_attn_prep LFM3: the per-head norm of q and k, RoPE with one rounding from the layer kind's
//                   table, v, the head gate rne(sigmoid(rne(x)))
//
// Not bit-exact between these and the device: `exp` (the gate's sigmoid: OpenCL's ulp bound).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mdspan>
#include <vector>

#include "kernels/moe_ref.h"   // f32 / rne / rf

namespace lfm3_ref {

using moe_ref::f32;
using moe_ref::rf;
using moe_ref::rne;

constexpr float kEps = 1e-5f;
constexpr uint32_t kHidden = 2048, kHd = 128, kQHeads = 16, kKvHeads = 4, kTaps = 7, kG = 16;
constexpr uint32_t kQkvN = (kQHeads + 2 * kKvHeads) * kHd + kQHeads;   // q||k||v||gate, 3088
constexpr uint32_t kQkvLd = 3328;                                       // its partials' pitch (pad 256)

inline float rstd_of(const float* sumsq, uint32_t M, uint32_t m, uint32_t K, uint32_t G) {
  const std::mdspan sq(sumsq, G, M);
  float total = 0.f;
  for (uint32_t g = 0; g < G; ++g) total += sq[g, m];
  return 1.0f / std::sqrt(total / float(K) + kEps);
}
inline uint16_t norm_elem(float x, float rstd, float w) { return rne(rf(x * rstd) * w); }

// rows [0, C) of resid at pitch K; sums [G][M]
inline void norm_finish(const float* sumsq, const uint16_t* resid, const float* w, uint16_t* x, uint32_t C,
                        uint32_t M, uint32_t K = kHidden, uint32_t G = kG) {
  const std::mdspan res(resid, C, K);
  const std::mdspan out(x, C, K);
  for (uint32_t m = 0; m < C; ++m) {
    const float rstd = rstd_of(sumsq, M, m, K, G);
    for (uint32_t k = 0; k < K; ++k) out[m, k] = norm_elem(f32(res[m, k]), rstd, w[k]);
  }
}

inline void post_add(const float* sumsq_a, const uint16_t* a, const float* w, uint16_t* resid, float* sumsq_out,
                     uint32_t C, uint32_t M, uint32_t K = kHidden, uint32_t G = kG) {
  const uint32_t chunk = (K + G - 1) / G, wg = 256;
  std::vector<float> red(wg);
  const std::mdspan in(a, C, K);
  const std::mdspan res(resid, C, K);
  const std::mdspan sq(sumsq_out, G, M);
  for (uint32_t m = 0; m < C; ++m) {
    const float rstd = rstd_of(sumsq_a, M, m, K, G);
    uint16_t* rp = &res[m, 0];
    for (uint32_t g = 0; g < G; ++g) {
      const uint32_t k0 = g * chunk, k1 = std::min(K, k0 + chunk);
      for (uint32_t i = 0; i < wg; ++i) {
        float acc2 = 0.f;
        for (uint32_t k = k0 + i; k < k1; k += wg) {
          const uint16_t n = norm_elem(f32(in[m, k]), rstd, w[k]);
          const uint16_t r = rne(f32(rp[k]) + f32(n));
          rp[k] = r;
          const float v = f32(r);
          acc2 = std::fma(v, v, acc2);
        }
        red[i] = acc2;
      }
      for (uint32_t stride = wg / 2; stride > 0; stride >>= 1)
        for (uint32_t i = 0; i < stride; ++i) red[i] += red[i + stride];
      sq[g, m] = red[0];
    }
  }
}

// partials [C][3 K] (B | C | x), taps [K][7] -> y [C][K]
inline void short_conv(const float* partials, const float* taps, uint16_t* y, uint32_t C, uint32_t K = kHidden) {
  const std::mdspan part(partials, C, size_t(3) * K);
  const std::mdspan tp(taps, K, kTaps);
  const std::mdspan out(y, C, K);
  for (uint32_t t = 0; t < C; ++t)
    for (uint32_t c = 0; c < K; ++c) {
      float acc = 0.0f;
      for (uint32_t k = 0; k < kTaps; ++k) {
        if (t + k < kTaps - 1) continue;
        const uint32_t row = t + k - (kTaps - 1);
        const float bx = rf(rf(part[row, c]) * rf(part[row, 2 * K + c]));
        const float p = bx * tp[c, k];
        acc = acc + p;
      }
      out[t, c] = rne(rf(part[t, K + c]) * rf(acc));
    }
}

// One head: the RMSNorm with w (Σ² by a 128-lane tree), then RoPE from the bf16-valued row `cs` [2][64], one
// rounding.
inline void head_norm_rope(const float* xb, const float* w, const float* cs, uint16_t* out) {
  float red[kHd];
  for (uint32_t d = 0; d < kHd; ++d) red[d] = std::fma(xb[d], xb[d], 0.0f);
  for (uint32_t stride = kHd / 2; stride > 0; stride >>= 1)
    for (uint32_t d = 0; d < stride; ++d) red[d] += red[d + stride];
  const float rstd = 1.0f / std::sqrt(red[0] / float(kHd) + kEps);
  float y[kHd];
  for (uint32_t d = 0; d < kHd; ++d) y[d] = f32(norm_elem(xb[d], rstd, w[d]));
  for (uint32_t d = 0; d < kHd; ++d) {
    const uint32_t ii = d % (kHd / 2);
    const float c = cs[ii], s = cs[kHd / 2 + ii];
    const float rot = d < kHd / 2 ? -y[d + kHd / 2] : y[d - kHd / 2];
    const float yc = y[d] * c;
    const float rs = rot * s;
    out[d] = rne(yc + rs);
  }
}

struct Prep {
  std::vector<float> q;        // [q_heads][128] (bf16 values)
  std::vector<uint16_t> k, v;  // [kv_heads][128]
  std::vector<float> gate;     // [q_heads] (bf16 values)
};
// Row m of q||k||v||gate's fp32 partials [..][kQkvLd]; `qkn` q_norm [128] then k_norm [128]; `cs` the row's RoPE.
inline Prep attn_prep(const float* partials, uint32_t m, const float* qkn, const float* cs) {
  auto col = [&](size_t c) { return rf(partials[size_t(m) * kQkvLd + c]); };
  Prep p;
  p.q.resize(size_t(kQHeads) * kHd);
  p.k.resize(size_t(kKvHeads) * kHd);
  p.v.resize(size_t(kKvHeads) * kHd);
  p.gate.resize(kQHeads);
  const std::mdspan q(p.q.data(), kQHeads, kHd);
  const std::mdspan k(p.k.data(), kKvHeads, kHd);
  const std::mdspan v(p.v.data(), kKvHeads, kHd);
  float xb[kHd];
  uint16_t out[kHd];
  for (uint32_t h = 0; h < kQHeads; ++h) {
    for (uint32_t d = 0; d < kHd; ++d) xb[d] = col(size_t(h) * kHd + d);
    head_norm_rope(xb, qkn, cs, out);
    for (uint32_t d = 0; d < kHd; ++d) q[h, d] = f32(out[d]);
    const float g = col(size_t(kQHeads + 2 * kKvHeads) * kHd + h);
    p.gate[h] = rf(1.0f / (1.0f + std::exp(-g)));
  }
  for (uint32_t j = 0; j < kKvHeads; ++j) {
    for (uint32_t d = 0; d < kHd; ++d) xb[d] = col(size_t(kQHeads) * kHd + size_t(j) * kHd + d);
    head_norm_rope(xb, qkn + kHd, cs, &k[j, 0]);
    for (uint32_t d = 0; d < kHd; ++d) v[j, d] = rne(col(size_t(kQHeads + kKvHeads) * kHd + size_t(j) * kHd + d));
  }
  return p;
}

// Whether row q sees key k: `set` on a full layer (S the state's rows, span[r] = {first, end} of row r's question;
// a state row's span is unused), causal in the window on a sliding one.
inline bool visible(uint32_t q, uint32_t k, bool sliding, uint32_t window, uint32_t S, const uint32_t* span) {
  if (sliding) return k <= q && k + window > q;
  return q < S || k < S || (k >= span[2 * q] && k < span[2 * q + 1]);
}
// One (row, head)'s attention in fp64 over the visible keys, times the head's gate - a tolerance reference.
inline std::vector<double> attention(const float* q, const uint16_t* kc, const uint16_t* vc, uint32_t C, uint32_t t,
                                     uint32_t h, bool sliding, uint32_t window, uint32_t S, const uint32_t* span,
                                     float gate) {
  const uint32_t j = h / (kQHeads / kKvHeads);
  const std::mdspan qs(q, C, kQHeads, kHd);
  const std::mdspan ks(kc, C, kKvHeads, kHd);
  const std::mdspan vs(vc, C, kKvHeads, kHd);
  const float* qr = &qs[t, h, 0];
  std::vector<double> s(C, -INFINITY), o(kHd, 0.0);
  double mx = -INFINITY;
  for (uint32_t k = 0; k < C; ++k) {
    if (!visible(t, k, sliding, window, S, span)) continue;
    double a = 0;
    for (uint32_t d = 0; d < kHd; ++d) a += double(qr[d]) * f32(ks[k, j, d]);
    s[k] = a / std::sqrt(double(kHd));
    mx = std::max(mx, s[k]);
  }
  double l = 0;
  for (uint32_t k = 0; k < C; ++k) {
    if (s[k] == -INFINITY) continue;
    const double p = std::exp(s[k] - mx);
    l += p;
    for (uint32_t d = 0; d < kHd; ++d) o[d] += p * f32(vs[k, j, d]);
  }
  for (double& v : o) v = v / l * gate;
  return o;
}

}  // namespace lfm3_ref
