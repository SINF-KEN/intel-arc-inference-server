#pragma once
// CPU reference for prefill MoE block - src/kernels/prefill/pf_moe.cl and
// pf_moe_gemm.cl - every function with a twin in a kernel; the two must be edited
// together. Built on tests/kernels/moe_ref.h (decode reference), which it
// includes and does not change: the route row, the shape, rne / f32 and the decode
// combine are moe_ref's, so "prefill and decode combine by one rule" is a comparison
// between two functions of this directory (pf_moe_ref_test.cc), not a claim.
//
//   tmax()          the padded tile count of a C-row chunk (the formula
//                   runtime::qwen4exp::pf_tiles computes for the host)
//   sort()          pf_moe_sort: per-expert counts, the TM-padded tile table, the sorted
//                   rows (expert-major, ascending token within an expert, the shared expert
//                   last with its C tokens in order), pair_row, the header
//   gather()        pf_moe_gather / _i8: row r of the sorted A operand
//   dequant_block() pf_moe_dequant_*: one layout-1 int4 block as bf16 [K][N]
//   gemm_rows()     the grouped GEMM's arithmetic for ONE row against one expert block,
//                   fp32 in ascending k (the device's DPAS order differs: a tolerance)
//   grouped()       pf_moe_gemm's tile walk over the tile table: f(block, row) for every
//                   row of every live tile in [b0, b1)
//   combine_token() pf_moe_combine for one token and column: moe_down's epilogue over the
//                   sorted rows pair_row names
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mdspan>
#include <vector>

#include "common/bf16.h"
#include "kernels/prefill/pf_kernels.h"
#include "moe_ref.h"

namespace pf_moe_ref {

using moe_ref::f32;
using moe_ref::rne;
using moe_ref::Shape;
namespace k = kernels::pf_moe;
constexpr uint32_t kTm = k::kTileM;
constexpr uint32_t kNone = k::kNone;

// Σ_e ceil(c_e / TM) <= (C x top_k + experts x (TM - 1)) / TM, plus the shared expert's
// ceil(C / TM) tiles.
inline uint32_t tmax(const Shape& s, uint32_t C) {
  return (C * s.top_k + s.experts * (kTm - 1)) / kTm + (C + kTm - 1) / kTm;
}

struct Sorted {
  std::vector<uint32_t> hdr;        // k::hdr_words(experts)
  std::vector<uint32_t> tiles;      // [tmax][2]: (block, first row); padding (kNone, 0)
  std::vector<uint32_t> row_tok;    // [tmax x TM]: the token of each sorted row, kNone for
                                    // padding; rows past hdr[kHdrRows] are kNone here and
                                    // untouched on the device
  std::vector<uint32_t> pair_row;   // [C][top_k]: the sorted row of (token, slot)
  uint32_t tiles_used() const { return hdr[k::kHdrTiles]; }
  uint32_t rows_used() const { return hdr[k::kHdrRows]; }
  uint32_t shared_row() const { return hdr[k::kHdrSharedRow]; }
};

// pf_moe_sort over the route rows [C][moe_ref::kWords] (ids at kIds; ids past the last
// expert clamp to it, as the kernel's byte staging does).
inline Sorted sort(const uint32_t* route, uint32_t C, const Shape& s) {
  const uint32_t E = s.experts, K = s.top_k, T = tmax(s, C);
  const std::mdspan rt(route, C, moe_ref::kWords);
  std::vector<uint32_t> id_data(size_t(C) * K);
  const std::mdspan id(id_data.data(), C, K);
  for (uint32_t t = 0; t < C; ++t)
    for (uint32_t j = 0; j < K; ++j) id[t, j] = std::min(rt[t, moe_ref::kIds + j], E - 1);
  std::vector<uint32_t> cnt(E, 0), toff(E + 1, 0);
  for (uint32_t v : id_data) ++cnt[v];
  for (uint32_t e = 0; e < E; ++e) toff[e + 1] = toff[e] + (cnt[e] + kTm - 1) / kTm;
  const uint32_t ts = toff[E], st = (C + kTm - 1) / kTm, ntiles = ts + st, rs = ts * kTm;
  Sorted o;
  o.hdr.assign(k::hdr_words(E), 0);
  o.tiles.assign(size_t(T) * 2, 0);
  o.row_tok.assign(size_t(T) * kTm, kNone);
  o.pair_row.assign(size_t(C) * K, kNone);
  for (uint32_t t = 0; t < T; ++t) o.tiles[2 * t] = kNone;
  const std::mdspan pair_row(o.pair_row.data(), C, K);
  for (uint32_t e = 0; e < E; ++e) {
    const uint32_t t0 = toff[e], r0 = t0 * kTm;
    for (uint32_t i = 0; i < toff[e + 1] - t0; ++i) {
      o.tiles[2 * (t0 + i)] = e;
      o.tiles[2 * (t0 + i) + 1] = r0 + i * kTm;
    }
    uint32_t p = 0;
    for (uint32_t t = 0; t < C; ++t)
      for (uint32_t j = 0; j < K; ++j)
        if (id[t, j] == e) {
          o.row_tok[r0 + p] = t;
          pair_row[t, j] = r0 + p;
          ++p;
        }
  }
  for (uint32_t i = 0; i < st; ++i) {
    o.tiles[2 * (ts + i)] = s.shared_block();
    o.tiles[2 * (ts + i) + 1] = rs + i * kTm;
  }
  for (uint32_t i = 0; i < st * kTm; ++i) o.row_tok[rs + i] = i < C ? i : kNone;
  o.hdr[k::kHdrTiles] = ntiles;
  o.hdr[k::kHdrSharedRow] = rs;
  o.hdr[k::kHdrRows] = ntiles * kTm;
  o.hdr[k::kHdrC] = C;
  for (uint32_t e = 0; e < E; ++e) o.hdr[k::kHdrCount + e] = cnt[e];
  o.hdr[k::kHdrCount + E] = C;
  return o;
}

// pf_moe_sort_mw.cl's work items: each block's tiles `mi` rows at a time, (block, first row, rows, 0), in tile-table
// order, NONE to (C top_k + experts (mi - 1)) / mi + ceil(C / mi).
inline uint32_t items_bound(const Shape& s, uint32_t C, uint32_t mi) {
  return (C * s.top_k + s.experts * (mi - 1)) / mi + (C + mi - 1) / mi;
}
inline std::vector<uint32_t> items(const Sorted& st, const Shape& s, uint32_t C, uint32_t mi) {
  std::vector<uint32_t> it;
  for (uint32_t t = 0; t < st.tiles_used();) {
    const uint32_t e = st.tiles[2 * t], r0 = st.tiles[2 * t + 1];
    uint32_t n = 1;
    while (t + n < st.tiles_used() && n * kTm < mi && st.tiles[2 * (t + n)] == e) ++n;
    it.insert(it.end(), {e, r0, n * kTm, 0});
    t += n;
  }
  while (it.size() / 4 < items_bound(s, C, mi)) it.insert(it.end(), {kNone, 0, 0, 0});
  return it;
}

// pf_moe_sort_mw.cl's walk: per block of `tb` tokens the experts' counts, a prefix over the
// blocks per expert (an expert's first row of each block), then each block's pairs scattered in ascending (token,
// slot) order. pf_moe_ref_test holds it equal to sort() - the reason the kernel is bitwise the one-work-group sort.
inline Sorted sort_blocked(const uint32_t* route, uint32_t C, const Shape& s, uint32_t tb = 64) {
  const uint32_t E = s.experts, K = s.top_k, nblk = (C + tb - 1) / tb;
  const std::mdspan rt(route, C, moe_ref::kWords);
  auto id = [&](uint32_t t, uint32_t j) { return std::min(rt[t, moe_ref::kIds + j], E - 1); };
  std::vector<uint32_t> cnt_data(size_t(nblk) * E, 0), tot(E, 0), toff(E + 1, 0);
  const std::mdspan cnt(cnt_data.data(), nblk, E);
  for (uint32_t t = 0; t < C; ++t)
    for (uint32_t j = 0; j < K; ++j) ++cnt[t / tb, id(t, j)];
  for (uint32_t b = 0; b < nblk; ++b)
    for (uint32_t e = 0; e < E; ++e) tot[e] += cnt[b, e];
  for (uint32_t e = 0; e < E; ++e) toff[e + 1] = toff[e] + (tot[e] + kTm - 1) / kTm;
  Sorted o = sort(route, C, s);   // the tiles, padding rows, shared rows and header: the same formulas
  std::fill(o.row_tok.begin(), o.row_tok.begin() + toff[E] * kTm, kNone);
  std::fill(o.pair_row.begin(), o.pair_row.end(), kNone);
  const std::mdspan pair_row(o.pair_row.data(), C, K);
  for (uint32_t e = 0; e < E; ++e) {
    uint32_t run = toff[e] * kTm;
    for (uint32_t b = 0; b < nblk; ++b) {
      const uint32_t v = cnt[b, e];
      cnt[b, e] = run;
      run += v;
    }
  }
  for (uint32_t b = 0; b < nblk; ++b)
    for (uint32_t t = b * tb; t < std::min(C, (b + 1) * tb); ++t)
      for (uint32_t j = 0; j < K; ++j) {
        const uint32_t row = cnt[b, id(t, j)]++;
        o.row_tok[row] = t;
        pair_row[t, j] = row;
      }
  return o;
}

// Row r of the sorted A operand: x row row_tok[r], or zeros for a padding row. `width`
// elements of T per row (bf16 hidden, or int8 hidden bytes).
template <class T>
std::vector<T> gather(const Sorted& st, const T* x, uint32_t width) {
  std::vector<T> g(size_t(st.rows_used()) * width, T(0));
  const std::mdspan xs(x, st.hdr[k::kHdrC], width), gs(g.data(), st.rows_used(), width);
  for (uint32_t r = 0; r < st.rows_used(); ++r)
    if (st.row_tok[r] != kNone) std::copy_n(&xs[st.row_tok[r], 0], width, &gs[r, 0]);
  return g;
}

// One layout-1 int4 block (K x N, the loader's expert layout) as bf16 [K][N]: pf_dequant_slab's
// rne((q - 8) x scale).
inline std::vector<uint16_t> dequant_block(const uint32_t* blk, uint32_t K, uint32_t N) {
  std::vector<uint16_t> out_data(size_t(K) * N);
  const std::mdspan out(out_data.data(), K, N);
  const uint32_t G = K / 64;
  for (uint32_t n = 0; n < N; ++n)
    for (uint32_t g = 0; g < G; ++g) {
      const uint32_t* tile = blk + (size_t(n / 16) * G + g) * 136;
      const uint32_t sw = tile[128 + (n % 16) / 2];
      const float scale = common::f16_to_f32(uint16_t(n % 2 == 0 ? sw & 0xFFFFu : sw >> 16));
      for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t word = tile[j * 16 + n % 16];
        for (uint32_t i = 0; i < 8; ++i) {
          const int q = int((word >> (4 * i)) & 0xFu) - 8;
          out[g * 64 + j * 8 + i, n] = rne(float(q) * scale);
        }
      }
    }
  return out_data;
}

// One row a [K] (bf16) against a bf16 [K][N] block: fp32 sums in ascending k (each
// bf16 x bf16 product is exact in fp32).
inline std::vector<float> gemm_rows(const uint16_t* a, const uint16_t* b, uint32_t K, uint32_t N) {
  std::vector<float> o(N, 0.0f);
  const std::mdspan bm(b, K, N);
  for (uint32_t kk = 0; kk < K; ++kk) {
    const float av = f32(a[kk]);
    if (av == 0.0f) continue;
    for (uint32_t n = 0; n < N; ++n) o[n] += av * f32(bm[kk, n]);
  }
  return o;
}

// gate||up's SiLU epilogue over one row's N = 2 x inter interleaved sums (moe_ref::silu_up
// per intermediate column): bf16 [inter].
inline std::vector<uint16_t> silu_row(const std::vector<float>& gu, uint32_t inter) {
  std::vector<uint16_t> h(inter);
  for (uint32_t i = 0; i < inter; ++i)
    h[i] = moe_ref::silu_up(gu[moe_ref::gate_col(i)], gu[moe_ref::up_col(i)]);
  return h;
}

// pf_moe_gemm's walk: every row of every live tile whose block is in [b0, b1), in tile
// order, f(block, row). The device runs the same (tile, row) set, each work-group one tile.
template <class F>
void grouped(const Sorted& st, uint32_t b0, uint32_t b1, F f) {
  const uint32_t T = uint32_t(st.tiles.size() / 2);
  for (uint32_t t = 0; t < T; ++t) {
    const uint32_t b = st.tiles[2 * t];
    if (b == kNone || b < b0 || b >= b1) continue;
    for (uint32_t i = 0; i < kTm; ++i) f(b, st.tiles[2 * t + 1] + i);
  }
}

// pf_moe_combine for token t, column n: y the bf16 [rows][hidden] down outputs (rne'd),
// `route` the token's route row, resid the column's residual in.
inline uint16_t combine_token(const Sorted& st, const uint32_t* route_row, const uint16_t* y,
                              uint32_t hidden, const Shape& s, uint32_t t, uint32_t n,
                              uint16_t resid) {
  const std::mdspan ys(y, st.rows_used(), hidden);
  const std::mdspan pair_row(st.pair_row.data(), st.pair_row.size() / s.top_k, s.top_k);
  float sum = 0.0f;
  for (uint32_t j = 0; j < s.top_k; ++j) {
    float w;
    std::memcpy(&w, &route_row[moe_ref::kWeights + j], 4);
    const uint16_t d_b = ys[pair_row[t, j], n];
    sum += f32(rne(f32(d_b) * w));
  }
  float sg;
  std::memcpy(&sg, &route_row[moe_ref::kSharedGate], 4);
  const uint16_t r_b = rne(sum);
  const uint16_t ds_b = ys[st.shared_row() + t, n];
  const uint16_t sh_b = rne(f32(ds_b) * sg);
  const uint16_t o_b = rne(f32(r_b) + f32(sh_b));
  return rne(f32(resid) + f32(o_b));
}

}  // namespace pf_moe_ref
