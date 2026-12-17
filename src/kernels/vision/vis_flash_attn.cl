// vis_flash_attn - the vision tower's attention on the matrix engine: the same function as vis_attn (softmax(q k^T /
// sqrt(HD)) v over the patches of ONE frame, no mask, 16 heads of HD = 72; Inkling's tower builds it with HD = 64 as
// vis_flash_attn_hd64), the same arguments, layout and grid meaning, in the form of the prefill's pf_flash_attn.
// vis_attn (vis_attn_hd64 for Inkling) stays as the reference this is checked against (tools/probe/vision_pocl.py and
// tools/probe/inkling_vision_pocl.py on the CPU through an emulation of the extensions used here, tests/runtime/
// vis_flash_attn_test.cc on the card).
//
// Work split. A sub-group (SIMD16) owns 8 * RB = 16 query rows of one head; a work-group is NSG = 4 sub-groups on
// consecutive 16-row blocks of the SAME head (64 rows), so they read the same K and V tiles at about the same time
// and those reads hit the L1. Q is read once into registers (RB x 5 operands). The head's keys are walked KT = 64 at
// a time, so the softmax's reductions and the rescale of O (10 float8) are paid once a 64 keys. The binary uses the
// 256 registers of -cl-intel-256-GRF-per-thread; ocloc reports no spill at RB = 2 with KT = 32 or 64, and spills 121
// registers at RB = 3 and 212 at RB = 4 (KT = 32); HD = 64 spills none either (RB = 3 spills 104 there). HD (the head
// size, a multiple of 8), RB, NSG and KT are defines; kernels::vision::kFlashQueries is 8 * RB * NSG. A sub-group
// wholly past the frame's end does the same walk on zero rows and stores nothing (at most NSG - 1 of them in the last
// work-group of a head), so no sub-group leaves early.
//
// Operands. HD = 72 is 4.5 dim atoms of 16; the fifth atom is 8 dims and 8 zeros (HD = 64 is 4 whole atoms and has no
// fifth). Q, K and V are 2D block surfaces of one head's plane, HD bf16 (144 bytes; 128 at HD = 64) wide, `seg0 +
// seg_len` rows high: the hardware reads zero for whatever lies outside the surface, which gives the zero dims 72..79
// and zero rows past the frame's end. vis_qkv writes only rows below the frame's patch count, so the rows between the
// frame's end and rows_total are uninitialised memory that may hold NaN, and they must never reach a DPAS (not even as
// P = 0 times a NaN): the surface's height is the frame's end and nothing past it is read.
//   Q   A operand, 8 rows x 16 dims a read (16b_8r16x2c for two whole atoms, 16b_8r16x1c for the last)
//   K^T B operand, lane = key, 16 keys x 16 dims a 32-bit transposed read
//   V   B operand, 32 keys x 16 dims a VNNI read (the two halves of its 16 dwords are the PV DPAS's two key atoms)
// S = Q K^T is an accumulator float8 a lane: component = query row, lane = key, which is exactly the A operand
// layout, so P (rounded to bf16) goes into P V with no data movement.
//
// Numerics. Scores are fp32 sums of the DPAS over the dim atoms, times scale_log2 = log2(e) / sqrt(HD) (so every
// exponential is exp2), keys past the frame are -inf; an fp32 online softmax: m, corr = exp2(m_old - m_new), the row
// sums add the fp32 p. P is rounded to bf16 (rne) as the operand of P V, as torch's flash attention does and as
// vis_attn does not (it keeps P in fp32), so this kernel sits about where torch's bf16 attention sits, a few bf16 ulps
// from the fp32 result. The sum l is kept per lane through the walk and reduced once at the end. Output = O / l, rne
// to bf16, rows below seg_len and dims below HD only.
//
// Layout. `qkv` is vis_qkv's bf16 [3][16][rows_total][HD]; `seg0` is the frame's first row, `seg_len` its h * w;
// `out` is bf16 [rows_total][16 * HD] (column head * HD + d). Grid: (ceil(seg_len / 64), 16, 1) work-groups of 64 (4
// sub-groups of 16), one launch a frame.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#include "bf16.h"

#define HEADS 16
#ifndef HD
#define HD 72
#endif
#if HD % 8
#error "HD (the head size) must be a multiple of 8: a surface's pitch is a multiple of 16 bytes"
#endif
#define NDA ((HD + 15) / 16)       /* dim atoms of 16 (4.5 at HD = 72: the last reads 8 dims and 8 zeros) */
#define NPAIR (HD / 32)            /* pairs of whole atoms: one two-block read each */
#define HIDDEN (HEADS * HD)
#define SG 16
#ifndef RB
#define RB 2                       /* 8-row blocks a sub-group */
#endif
#ifndef NSG
#define NSG 4                      /* sub-groups a work-group */
#endif
#ifndef KT
#define KT 64                      /* keys a tile (a multiple of 32) */
#endif
#define NKA (KT / 16)              /* key atoms of S a tile */

__attribute__((reqd_work_group_size(SG * NSG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void vis_flash_attn(__global const ushort* restrict qkv, __global ushort* restrict out, uint seg0,
                             uint seg_len, uint rows_total, float scale_log2) {
  const uint l = get_sub_group_local_id();
  const uint head = get_group_id(1);
  const uint r0 = (get_group_id(0) * NSG + get_sub_group_id()) * (8 * RB);   // this sub-group's first query row
  const size_t plane = (size_t)rows_total * HD;
  __global void* const Q = (__global void*)(qkv + head * plane);
  __global void* const K = (__global void*)(qkv + (HEADS + head) * plane);
  __global void* const V = (__global void*)(qkv + (2 * HEADS + head) * plane);
  const int w = HD * 2, h = (int)(seg0 + seg_len), p = HD * 2;   // bytes; the surfaces end with the frame

  short8 qa[RB][NDA];
#pragma unroll
  for (uint rb = 0; rb < RB; ++rb) {
    const int y = (int)(seg0 + r0 + 8 * rb);
#pragma unroll
    for (uint a = 0; a < 2 * NPAIR; a += 2) {
      ushort t[16];
      intel_sub_group_2d_block_read_16b_8r16x2c(Q, w, h, p, (int2)((int)(16 * a), y), t);
      qa[rb][a] = as_short8(vload8(0, t));
      qa[rb][a + 1] = as_short8(vload8(0, t + 8));
    }
#pragma unroll
    for (uint a = 2 * NPAIR; a < NDA; ++a) {
      ushort t[8];
      intel_sub_group_2d_block_read_16b_8r16x1c(Q, w, h, p, (int2)((int)(16 * a), y), t);   // the zeros past HD
      qa[rb][a] = as_short8(vload8(0, t));
    }
  }

  float8 o[RB][NDA];
  float8 m[RB], lsum[RB];
#pragma unroll
  for (uint rb = 0; rb < RB; ++rb) {
    m[rb] = (float8)(-INFINITY);
    lsum[rb] = (float8)(0.0f);
#pragma unroll
    for (uint a = 0; a < NDA; ++a) o[rb][a] = (float8)(0.0f);
  }

  // a frame has patches: without this ocloc, which cannot see the walk run at least once, spills 53 registers
  __builtin_assume(seg_len > 0);
  for (uint t0 = 0; t0 < seg_len; t0 += KT) {
    float8 sacc[RB][NKA];
#pragma unroll
    for (uint rb = 0; rb < RB; ++rb)
#pragma unroll
      for (uint b = 0; b < NKA; ++b) sacc[rb][b] = (float8)(0.0f);
#pragma unroll
    for (uint a = 0; a < NDA; ++a)
#pragma unroll
      for (uint b = 0; b < NKA; ++b) {
        uint kb[8];   // 16 keys x 16 dims, lane = key (x in dwords)
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c(K, w, h, p, (int2)((int)(8 * a), (int)(seg0 + t0 + 16 * b)),
                                                            kb);
#pragma unroll
        for (uint rb = 0; rb < RB; ++rb)
          sacc[rb][b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[rb][a], as_int8(vload8(0, kb)), sacc[rb][b]);
      }

    // scale, mask, softmax (component r = row r0 + 8 rb + r, lane = key t0 + 16 b + l)
    short8 pa[RB][NKA];
#pragma unroll
    for (uint rb = 0; rb < RB; ++rb) {
      float8 tmax = (float8)(-INFINITY);
#pragma unroll
      for (uint b = 0; b < NKA; ++b) {
        const bool live = t0 + 16 * b + l < seg_len;
        sacc[rb][b] = live ? sacc[rb][b] * scale_log2 : (float8)(-INFINITY);
        tmax = fmax(tmax, sacc[rb][b]);
      }
      float8 mnew;
#define RED(r) mnew.s##r = fmax(m[rb].s##r, sub_group_reduce_max(tmax.s##r));
      RED(0) RED(1) RED(2) RED(3) RED(4) RED(5) RED(6) RED(7)
#undef RED
      const float8 corr = exp2(m[rb] - mnew);   // m = -inf on the first tile: 0
      float8 psum = (float8)(0.0f);
#pragma unroll
      for (uint b = 0; b < NKA; ++b) {
        const float8 pf = exp2(sacc[rb][b] - mnew);   // a masked key: 0
        psum += pf;
#define CV(r) pa[rb][b].s##r = as_short(rne_bf16(pf.s##r));
        CV(0) CV(1) CV(2) CV(3) CV(4) CV(5) CV(6) CV(7)
#undef CV
      }
      lsum[rb] = lsum[rb] * corr + psum;
      m[rb] = mnew;
#pragma unroll
      for (uint a = 0; a < NDA; ++a) o[rb][a] *= corr;
    }

    // O += P V: B = 32 keys x 16 dims of V (VNNI); its dwords 8 ks .. 8 ks + 7 are key atom 2 j + ks
#pragma unroll
    for (uint j = 0; j < NKA / 2; ++j)
#pragma unroll
      for (uint a = 0; a < NDA; ++a) {
        uint vb[16];
        intel_sub_group_2d_block_read_transform_16b_32r16x1c(V, w, h, p,
                                                             (int2)((int)(16 * a), (int)(seg0 + t0 + 32 * j)), vb);
#pragma unroll
        for (uint ks = 0; ks < 2; ++ks)
#pragma unroll
          for (uint rb = 0; rb < RB; ++rb)
            o[rb][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[rb][2 * j + ks], as_int8(vload8(0, vb + 8 * ks)),
                                                                o[rb][a]);
      }
  }

  // O / l; component r = row, lane = dim of the atom
#pragma unroll
  for (uint rb = 0; rb < RB; ++rb) {
    float8 lt;
#define SUM(r) lt.s##r = sub_group_reduce_add(lsum[rb].s##r);
    SUM(0) SUM(1) SUM(2) SUM(3) SUM(4) SUM(5) SUM(6) SUM(7)
#undef SUM
    const float8 inv = 1.0f / lt;
#pragma unroll
    for (uint a = 0; a < NDA; ++a) {
      const float8 v = o[rb][a] * inv;
      const uint d = 16 * a + l;
      __global ushort* const col = out + (size_t)seg0 * HIDDEN + head * HD + d;
      if (d < HD) {
#define ST(r) if (r0 + 8 * rb + r < seg_len) col[(size_t)(r0 + 8 * rb + r) * HIDDEN] = rne_bf16(v.s##r);
        ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7)
#undef ST
      }
    }
  }
}
