// vis_qkv - the attention input's epilogue: qkv Linear's bias, the axial 2D RoPE on q and k, and the head-major
// store the attention kernel reads. One pass over a chunk of rows.
//
// pf_gemm leaves the fp32 sums of the qkv Linear in C, [rows][ldc], columns (which, head, d) = which * HIDDEN + head *
// HD + d for which 0 q, 1 k, 2 v. Per element: u = bf16(C + bias) (the Linear's bf16 output). q and k then take
// transformers' apply_rotary_pos_emb_vision: in fp32, q' = q cos + rotated(q) sin, each product rounded to fp32 and the
// two added, the result rounded to bf16. cos / sin are the HD-wide angles the vision RoPE makes from the patch's grid
// position (row, column) and the host's inv_freq[HD / 4] (`inv_freq`, fp32, theta^(-4j / HD)):
//   half-split (Qwen, HD 72): rotated(q) = (-q[HD/2:], q[:HD/2]); angle j of the first half is the row's * inv_freq[j]
//     for j < HD/4, then the column's * inv_freq[j - HD/4]; the same HD/2 angles again for the second half
//   PAIRWISE (Inkling, HD 64): rotated(q) = (-q[1], q[0], -q[3], q[2], ...) on interleaved pairs (2j, 2j + 1), whose
//     angle j is the column's * inv_freq[j] for j < HD/4, then the row's * inv_freq[j - HD/4]
// v is u. A patch's (row, column) is decoded from its index as in vis_embed.cl (the merge-block order, the frame
// repeated t times). With CLS = 1 the rows are a sequence with one extra row in front of the patches (Inkling's class
// token): row 0 is at position (0, 0) and patch p, at row p + 1, at (row + 1, column + 1).
//
// Output `qkv` is bf16 [3][HEADS][rows_total][HD] (which, head, row, d); row `first + r` of the image for chunk row r.
//
// Defines (Qwen's values are the defaults): HIDDEN, HEADS, HD (HIDDEN = HEADS * HD, HEADS a multiple of 4), PAIRWISE,
// CLS.
//
// Grid: (rows in the chunk, 1, 1) work-groups of 2 HD: item = HD / 2 rotation pairs j x 4 head phases, each phase
// taking heads phase, phase + 4, phase + 8, ...: a work-item computes cos / sin of its pair once and rotates its heads'
// q and k with them, so a pair's cos / sin are computed 4 times a row, once by each phase.
#pragma OPENCL FP_CONTRACT OFF
#include "bf16.h"

#ifndef HIDDEN
#define HIDDEN 1152
#endif
#ifndef HEADS
#define HEADS 16
#endif
#ifndef HD
#define HD 72
#endif
#ifndef PAIRWISE
#define PAIRWISE 0
#endif
#ifndef CLS
#define CLS 0
#endif
#define HALF (HD / 2)
#define WG (HALF * 4)

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void vis_qkv(__global const float* restrict C, uint ldc, __global const ushort* restrict bias,
                      __global const float* restrict inv_freq, __global ushort* restrict qkv, uint first,
                      uint rows_total, uint grid_h, uint grid_w) {
  const uint lid = get_local_id(0);
  const uint r = get_group_id(0);
  const uint p = first + r;
  const uint j = lid % HALF, phase = lid / HALF;
  // the patch's grid position (the class row, row 0 of a CLS sequence, sits at 0, 0)
  const uint patch = p - CLS;
  const uint within = patch % (grid_h * grid_w);
  const uint bw = grid_w / 2;
  uint prow = (within / (4 * bw)) * 2 + (within / 2) % 2;
  uint pcol = ((within / 4) % bw) * 2 + within % 2;
#if CLS
  prow = p == 0 ? 0 : prow + 1;
  pcol = p == 0 ? 0 : pcol + 1;
#endif
#if PAIRWISE
  const float angle = (j < HALF / 2 ? (float)pcol * inv_freq[j] : (float)prow * inv_freq[j - HALF / 2]);
#else
  const float angle = (j < HALF / 2 ? (float)prow * inv_freq[j] : (float)pcol * inv_freq[j - HALF / 2]);
#endif
  const float cs = cos(angle), sn = sin(angle);
  __global const float* crow = C + (size_t)r * ldc;
  for (uint h = phase; h < HEADS; h += 4) {
    for (uint which = 0; which < 2; ++which) {
#if PAIRWISE
      const uint c1 = which * HIDDEN + h * HD + 2 * j, c2 = c1 + 1;
      const size_t o = (((size_t)which * HEADS + h) * rows_total + p) * HD + 2 * j, o2 = o + 1;
#else
      const uint c1 = which * HIDDEN + h * HD + j, c2 = c1 + HALF;
      const size_t o = (((size_t)which * HEADS + h) * rows_total + p) * HD + j, o2 = o + HALF;
#endif
      const float a = bf16f(rne_bf16(crow[c1] + bf16f(bias[c1])));
      const float b = bf16f(rne_bf16(crow[c2] + bf16f(bias[c2])));
      qkv[o] = rne_bf16(a * cs + (-b) * sn);
      qkv[o2] = rne_bf16(b * cs + a * sn);
    }
  }
  for (uint c = lid; c < HIDDEN; c += WG) {
    const uint h = c / HD, d = c % HD;
    qkv[(((size_t)2 * HEADS + h) * rows_total + p) * HD + d] = rne_bf16(crow[2 * HIDDEN + c] + bf16f(bias[2 * HIDDEN + c]));
  }
}
