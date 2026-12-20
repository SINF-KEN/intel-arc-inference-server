// ink_int8.cl - Inkling's int8 prompt linears (`--prefill-backend l0-int8`), h8 form at a 256-wide
// rotation (hidden 2304 is nine 256 blocks, not whole 1024 ones). R_K = D_K blockdiag(H_256) / 16 over K, orthonormal,
// D_K the signs of ink_sign below; x R_K . W R_K = x . W, so the GEMM (pf_int8.cl's pf_gemm_i8) multiplies int8
// rotated rows by int8 rotated columns with the scales in its epilogue.
//
//   ink_quant_rot(x, xq, xs)          grid (rows), WG 16 K / 256   bf16 x [rows][K] -> int8 (x R_K) [rows][K], per-row
//                                                                 scale xs = max |x R_K| / 127 (pf_quant_had's rule)
//   ink_quant_rot_g64(x, xq, xs)      grid (rows), WG 16 K / 256   the same rotation, a scale a row and 64-k group
//                                                                 (xs [rows][K / 64]): pf_moe_i8.cl INK_S4's rows
//   ink_rot_weight(w, sc, w8, ws, N)   grid (N), WG 16             load time: the int8 weight (tile layout
//                                                                 [N / 16][K][16], its row scale sc[n]) -> int8
//                                                                 (q R_K) per column at max / 127, pf_gemm_i8's
//                                                                 w8 [K / 4][N] words, ws[n] = sc[n] x max / 127
//   ink_s4_weight(w, s4, N, gk)       grid (N, experts), WG 16   load time, two cards: the NVFP4 gate||up blocks
//                                                                 (expert_fp.h's layout) -> rotated s4 blocks, a step
//                                                                 every gk k (pf_moe_w4a8.cl INK_S4), below
//
// The block walk: lane l holds block element 16 j + l (j = 0 .. 15); index bits 0-3 are lane shuffles, 4-7 register
// butterflies. The weight's FWHT is exact (integers, then a power of two); the activation's rounds in fp32.
//
// QUANT_F32 1 (the `_F32` binaries): ink_quant_rot and ink_quant_rot_g64 read fp32 rows - a producer's values before
// their bf16 rounding (the flash attention's OUT_F32 rows) - and are tests/kernels/rotq_ref.h's bytes (block 256,
// 1 / 16, ink_sign): the per-row rule is unchanged; a 64-k group's factor is the reference's 127 / max (the bf16
// form's is 1 / (max / 127)).
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#include "bf16.h"

#ifndef K
#error "ink_int8: K (a multiple of 256) must be defined"
#endif
#if K % 256
#error "ink_int8: K is whole 256 blocks"
#endif
#define SG 16
#define NBLK (K / 256)
#ifndef QUANT_F32
#define QUANT_F32 0
#endif
#if QUANT_F32
#define QUANT_X_T float
#define QUANT_X(v) (v)
#else
#define QUANT_X_T ushort
#define QUANT_X(v) bf16f(v)
#endif

// D_K: a fixed pseudo-random sign a k (bit 15 of a Knuth multiplicative hash).
inline float ink_sign(uint k) { return ((k * 2654435761u) >> 15) & 1u ? -1.0f : 1.0f; }

inline void ink_fwht256(float* v, uint l) {
#pragma unroll
  for (uint h = 1u; h < 16u; h <<= 1)
#pragma unroll
    for (uint j = 0; j < 16u; ++j) {
      const float o = sub_group_shuffle_xor(v[j], h);
      v[j] = (l & h) ? o - v[j] : v[j] + o;
    }
#pragma unroll
  for (uint h = 1u; h < 16u; h <<= 1)
#pragma unroll
    for (uint j = 0; j < 16u; ++j)
      if ((j & h) == 0u) {
        const float a = v[j], c = v[j + h];
        v[j] = a + c;
        v[j + h] = a - c;
      }
#pragma unroll
  for (uint j = 0; j < 16u; ++j) v[j] *= (1.0f / 16.0f);
}

__attribute__((reqd_work_group_size(SG * NBLK, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ink_quant_rot(__global const QUANT_X_T* restrict x, __global char* restrict xq,
                            __global float* restrict xs) {
  const uint m = get_group_id(0), b = get_sub_group_id(), l = get_sub_group_local_id();
  __local float red[NBLK];
  const size_t base = (size_t)m * K + b * 256u;
  float v[16];
#pragma unroll
  for (uint j = 0; j < 16u; ++j) v[j] = QUANT_X(x[base + 16u * j + l]) * ink_sign(b * 256u + 16u * j + l);
  ink_fwht256(v, l);
  float amax = 0.0f;
#pragma unroll
  for (uint j = 0; j < 16u; ++j) amax = fmax(amax, fabs(v[j]));
  amax = sub_group_reduce_max(amax);
  if (l == 0u) red[b] = amax;
  barrier(CLK_LOCAL_MEM_FENCE);
  amax = 0.0f;
  for (uint i = 0; i < (uint)NBLK; ++i) amax = fmax(amax, red[i]);
  const float scale = amax / 127.0f;
  const float iv = scale == 0.0f ? 0.0f : 1.0f / scale;
  if (b == 0u && l == 0u) xs[m] = scale;
#pragma unroll
  for (uint j = 0; j < 16u; ++j) xq[base + 16u * j + l] = convert_char_sat_rte(v[j] * iv);
}

// A 64-k group q of block b is v[4 q .. 4 q + 3] of every lane.
__attribute__((reqd_work_group_size(SG * NBLK, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ink_quant_rot_g64(__global const QUANT_X_T* restrict x, __global char* restrict xq,
                                __global float* restrict xs) {
  const uint m = get_group_id(0), b = get_sub_group_id(), l = get_sub_group_local_id();
  const size_t base = (size_t)m * K + b * 256u;
  float v[16];
#pragma unroll
  for (uint j = 0; j < 16u; ++j) v[j] = QUANT_X(x[base + 16u * j + l]) * ink_sign(b * 256u + 16u * j + l);
  ink_fwht256(v, l);
#pragma unroll
  for (uint q = 0; q < 4u; ++q) {
    const float amax = sub_group_reduce_max(
        fmax(fmax(fabs(v[4u * q]), fabs(v[4u * q + 1u])), fmax(fabs(v[4u * q + 2u]), fabs(v[4u * q + 3u]))));
    const float scale = amax / 127.0f;
#if QUANT_F32
    const float iv = amax > 0.0f ? 127.0f / amax : 0.0f;
#else
    const float iv = scale == 0.0f ? 0.0f : 1.0f / scale;
#endif
    if (l == 0u) xs[(size_t)m * (K / 64u) + 4u * b + q] = scale;
#pragma unroll
    for (uint j = 4u * q; j < 4u * q + 4u; ++j) xq[base + 16u * j + l] = convert_char_sat_rte(v[j] * iv);
  }
}

__attribute__((reqd_work_group_size(SG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ink_rot_weight(__global const char* restrict w, __global const float* restrict sc,
                             __global uchar* restrict w8, __global float* restrict ws, uint N) {
  const uint n = get_group_id(0), l = get_sub_group_local_id();
  __global const char* col = w + (size_t)(n / 16u) * K * 16u + n % 16u;
  float amax = 0.0f;
  for (uint b = 0; b < (uint)NBLK; ++b) {
    float v[16];
#pragma unroll
    for (uint j = 0; j < 16u; ++j) {
      const uint k = b * 256u + 16u * j + l;
      v[j] = (float)col[(size_t)k * 16u] * ink_sign(k);
    }
    ink_fwht256(v, l);
#pragma unroll
    for (uint j = 0; j < 16u; ++j) amax = fmax(amax, fabs(v[j]));
  }
  amax = sub_group_reduce_max(amax);
  const float iv = amax == 0.0f ? 0.0f : 127.0f / amax;
  if (l == 0u) ws[n] = sc[n] * (amax == 0.0f ? 1.0f : amax / 127.0f);
  for (uint b = 0; b < (uint)NBLK; ++b) {
    float v[16];
#pragma unroll
    for (uint j = 0; j < 16u; ++j) {
      const uint k = b * 256u + 16u * j + l;
      v[j] = (float)col[(size_t)k * 16u] * ink_sign(k);
    }
    ink_fwht256(v, l);
#pragma unroll
    for (uint j = 0; j < 16u; ++j) {
      const uint k = b * 256u + 16u * j + l;
      w8[((size_t)(k / 4u) * N + n) * 4u + k % 4u] = (uchar)convert_char_sat_rte(v[j] * iv);
    }
  }
}

// ink_s4_weight - the `l0-int8` prompt pass's copy of the NVFP4 gate||up on two cards (each card holds half the
// experts' bytes, so the copy fits; decode keeps reading the NVFP4 blocks). A column's values (E2M1 code x E4M3 block
// scale, the outer scale left out) rotated along k by R_K as ink_rot_weight's, then a step every `gk` k (a multiple of
// 64): q = clamp(rint(v / step), -8, 7), the step an f16 chosen as the one of max |v| / {6, 6.5, 7, 7.5, 8} (rounded to
// f16) with the least squared error. The E2M1 levels (0, 0.5, 1, 1.5, 2, 3, 4, 6) under four block scales sit on no
// uniform grid; rotated they spread (inkling2_pf_moe_test's codes: a step every 256 k 10.9 % relative RMS against the
// NVFP4 values, unrotated a step every 64 k 11.5 %). The block's outer scale (its last word) is copied after the s4
// block. Work-group (column n, expert e), lane l holding k = 16 i + l in v[i]; the s4 tile is pf_moe_w4a8.cl's layout
// 1 (word j of lane n % 16 = k 8 j .. 8 j + 7 of the tile's 64, nibble k % 8 = q + 8; 16 f16 steps after the 128 code
// words, the group's step in each of its tiles).
#define WFMT 1
#include "expert_fp.h"
#define S4_TILE_U32 136
#define S4_G (K / 64u)
__attribute__((reqd_work_group_size(SG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ink_s4_weight(__global const uint* restrict w, __global uint* restrict s4, uint N, uint gk) {
  const uint n = get_group_id(0), e = get_group_id(1), l = get_sub_group_local_id();
  const size_t tiles = (size_t)(N / 16u) * S4_G;
  __global const uint* restrict src = w + (size_t)e * (tiles * TILE_U32 + 1u);
  __global uint* restrict dst = s4 + (size_t)e * (tiles * S4_TILE_U32 + 1u);
  if (n == 0u && l == 0u) dst[tiles * S4_TILE_U32] = src[tiles * TILE_U32];
  float v[K / 16];
  for (uint b = 0; b < (uint)NBLK; ++b) {
#pragma unroll
    for (uint j = 0; j < 16u; ++j) {
      const uint k = b * 256u + 16u * j + l;
      __global const uint* restrict tile = src + ((size_t)(n / 16u) * S4_G + k / 64u) * TILE_U32;
      v[16u * b + j] = fp_weight(FP_TILE_WORD(tile, n % 16u, k % 64u), k % 8u, fp_tile_scale(tile, n % 16u, k % 64u)) *
                       ink_sign(k);
    }
    ink_fwht256(v + 16u * b, l);
  }
  const float cand[5] = {6.0f, 6.5f, 7.0f, 7.5f, 8.0f};
  for (uint g0 = 0; g0 < (uint)K; g0 += gk) {
    const uint i0 = g0 / 16u, i1 = (g0 + gk) / 16u;
    float amax = 0.0f;
    for (uint i = i0; i < i1; ++i) amax = fmax(amax, fabs(v[i]));
    amax = sub_group_reduce_max(amax);
    half best = (half)0.0f;
    float least = INFINITY;
    for (uint c = 0; c < 5u; ++c) {
      const half h = convert_half_rte(amax / cand[c]);
      const float st = (float)h;
      if (st == 0.0f) continue;
      float sse = 0.0f;
      for (uint i = i0; i < i1; ++i) {
        const float d = clamp(rint(v[i] / st), -8.0f, 7.0f) * st - v[i];
        sse = fma(d, d, sse);
      }
      sse = sub_group_reduce_add(sse);
      if (sse < least) {
        least = sse;
        best = h;
      }
    }
    const float st = (float)best;
    for (uint i = i0; i < i1; ++i) {
      const uint k = 16u * i + l;
      const int q = st == 0.0f ? 0 : (int)clamp(rint(v[i] / st), -8.0f, 7.0f);
      uint word = ((uint)(q + 8) & 15u) << (4u * (l % 8u));   // the octet's eight nibbles OR-ed across its lanes
      word |= intel_sub_group_shuffle_xor(word, 1u);
      word |= intel_sub_group_shuffle_xor(word, 2u);
      word |= intel_sub_group_shuffle_xor(word, 4u);
      __global uint* restrict out = dst + ((size_t)(n / 16u) * S4_G + k / 64u) * S4_TILE_U32;
      if (l % 8u == 0u) out[((k % 64u) / 8u) * 16u + n % 16u] = word;
      if (l == 0u && k % 64u == 0u) ((__global ushort*)(out + 128))[n % 16u] = as_ushort(best);
    }
  }
}
