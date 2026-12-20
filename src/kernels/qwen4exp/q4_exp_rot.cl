// q4_exp_rot.cl - the int3 routed experts' input rotation (Flash-Next's int3 export: each expert matrix is stored as
// W' = W R, R = blockdiag(H) over its input, H the 128 x 128 Sylvester Hadamard / sqrt(128) - symmetric, orthonormal;
// the card computes W'(R x) = W x). One sub-group a block of 128 values: the butterfly in fp32 at strides 1, 2, 4 ..
// 64 (a + b to the lower index, a - b to the upper), then one multiply by 1 / sqrt(128) (0x1.6a09e6p-4, sqrt(2) / 16
// rounded once), rounded to bf16 - tests/kernels/qwen4exp_ref.h q4_hadamard128 is the host twin, bit for bit.
//
//   q4_rot_x(x, x_rot)          ROT_X   grid (HIDDEN / 128 x 16, rows), WG 16
//       x_rot[r] = rne(R x[r]), the gate||up input of the routed slots (the shared slot keeps x)
//   q4_rot_h(h ...)             ROT_H   in place on the routed slots' SwiGLU rows (the down's input), bf16
//       ROT_ROWS 0 (decode): h [M][SLOTS][INTER], rows (m, slot < MOE_K), grid (INTER / 128 x 16, MOE_K, M)
//       ROT_ROWS 1 (prompt): h [rows][INTER], the routed items' rows [0, hdr[1]) (q4_pf_sort's header: the shared
//                expert's rows follow), grid (INTER / 128 x 16, a bound on the routed rows); `hdr` after h
//
// ROT_TP 1 (a tensor-parallel card's half, INTER = the card's 320 of 640): the card's columns are [320 r, + 320) of
// the expert's, so block 2 ([256, 384)) is half on each card. Its first six stages (strides 1 .. 32) run on each
// card's 64 values (A on card 0, B on card 1); the last stage (stride 64) is across the cards: each puts its 64 fp32
// into the peer's box (tp_mail.h) and takes the peer's, card 0 keeps (A + B) c and card 1 (A - B) c - the same
// additions as one card's butterfly, so the card halves are bitwise the one-card rotation's. Grid x 3 sub-groups a
// row: the card's two whole blocks and its half block. The box words: from box_at on, 64 a (row, slot), in a box of
// their own (decode: the card's rotation mailbox, every list's; the prompt pass: the chunk's) - the next call into the
// same words follows a crossing of both cards, so every word it puts was taken.
//
// ROT_Q64 1 (the int8 prompt pass's operands from fp32): the rotation reads fp32 rows and ends in the int8
// quantisation a 64-value group, with no bf16 rounding before or after it - v x RSCALE in fp32, m = the group's max
// |v|, the word sat(rte(v x (m > 0 ? 127 / m : 0))), the scale m / 127 (tests/kernels/rotq_ref.h: rotate at block
// 128, kInt3Scale, no signs, then quant_g64). A block's two groups are its lanes 0-7 and 8-15.
//   q4_rot_x_quant(xf, xqr, xsr)   ROT_X   grid (HIDDEN / 128 x 16, rows), WG 16
//       xf fp32 [rows][HIDDEN] (the hyper-connection fin's fp32 x) -> xqr int8 [rows][HIDDEN], xsr [rows][HIDDEN / 64]
//       (pf_moe_i8.cl's pf_moe_i8_quant layout): the routed items' gate||up rows
//   q4_rot_h_quant(h, hdr, hq, hs, the mailbox arguments)   ROT_H, ROT_ROWS 1, ROT_TP 1   q4_rot_h's grid
//       h fp32 [rows][INTER] (pf_moe_i8_gu's H_F32 rows), the routed rows [0, hdr[1]) -> hq int8 [rows][INTER], hs in
//       8-row blocks [rows / 8][INTER / 64][8] (pf_moe_i8_gu's layout). The card's half of the block across the cut
//       is one group: its 64 values after the mailbox stage.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define SG 16
#define RB 128
#define RSCALE 0x1.6a09e6p-4f

#include "bf16.h"
#ifndef ROT_Q64
#define ROT_Q64 0
#endif

// The butterfly's stages at strides 1 .. 4 over a lane's 8 consecutive values, then 8 .. 64 across lanes
// (lane ^ 1 .. lane ^ 8: the lower index takes a + b, the upper a - b).
inline void fwht8_lane(float* v) {
  for (uint s = 1; s < 8; s <<= 1)
    for (uint i = 0; i < 8; ++i)
      if ((i & s) == 0) {
        const float a = v[i], b = v[i + s];
        v[i] = a + b;
        v[i + s] = a - b;
      }
}
inline void fwht_cross(float* v, uint n, uint lane, uint lanes_upto) {
  for (uint d = 1; d < lanes_upto; d <<= 1) {
    const bool hi = (lane & d) != 0;
    for (uint i = 0; i < n; ++i) {
      const float o = intel_sub_group_shuffle_xor(v[i], d);
      v[i] = hi ? o - v[i] : v[i] + o;
    }
  }
}
// One whole block: p[0 .. 127] bf16 in, rotated bf16 out (in place allowed).
inline void rot_block(const __global ushort* src, __global ushort* dst, uint lane) {
  float v[8];
  const ushort8 in = vload8(lane, src);
  v[0] = bf16f(in.s0); v[1] = bf16f(in.s1); v[2] = bf16f(in.s2); v[3] = bf16f(in.s3);
  v[4] = bf16f(in.s4); v[5] = bf16f(in.s5); v[6] = bf16f(in.s6); v[7] = bf16f(in.s7);
  fwht8_lane(v);
  fwht_cross(v, 8, lane, SG);
  ushort8 out;
  out.s0 = rne_bf16(v[0] * RSCALE); out.s1 = rne_bf16(v[1] * RSCALE);
  out.s2 = rne_bf16(v[2] * RSCALE); out.s3 = rne_bf16(v[3] * RSCALE);
  out.s4 = rne_bf16(v[4] * RSCALE); out.s5 = rne_bf16(v[5] * RSCALE);
  out.s6 = rne_bf16(v[6] * RSCALE); out.s7 = rne_bf16(v[7] * RSCALE);
  vstore8(out, lane, dst);
}

#if ROT_Q64
// One whole block: p[0 .. 127] fp32 in; rotated, scaled and quantised - lanes 0-7 one 64-value group, 8-15 the next.
// The int8 words into q[0 .. 127]; the lane's group's scale is returned (the same in a group's eight lanes).
inline float rot_block_q64(const __global float* src, __global uchar* q, uint lane) {
  float v[8];
  vstore8(vload8(lane, src), 0, v);
  fwht8_lane(v);
  fwht_cross(v, 8, lane, SG);
  float m = 0.0f;
  for (uint i = 0; i < 8; ++i) {
    v[i] = v[i] * RSCALE;
    m = fmax(m, fabs(v[i]));
  }
  for (uint d = 1; d < 8; d <<= 1) m = fmax(m, intel_sub_group_shuffle_xor(m, d));
  const float inv = m > 0.0f ? 127.0f / m : 0.0f;
  char8 out;
  out.s0 = convert_char_sat_rte(v[0] * inv); out.s1 = convert_char_sat_rte(v[1] * inv);
  out.s2 = convert_char_sat_rte(v[2] * inv); out.s3 = convert_char_sat_rte(v[3] * inv);
  out.s4 = convert_char_sat_rte(v[4] * inv); out.s5 = convert_char_sat_rte(v[5] * inv);
  out.s6 = convert_char_sat_rte(v[6] * inv); out.s7 = convert_char_sat_rte(v[7] * inv);
  vstore8(as_uchar8(out), lane, q);
  return m / 127.0f;
}
#endif

#ifdef ROT_X
#if !defined(HIDDEN) || HIDDEN % RB != 0
#error "q4_rot_x: HIDDEN whole blocks of 128"
#endif
#if ROT_Q64
__attribute__((reqd_work_group_size(SG, 1, 1))) __attribute__((intel_reqd_sub_group_size(SG)))
__kernel void q4_rot_x_quant(__global const float* restrict xf, __global uchar* restrict xqr,
                             __global float* restrict xsr) {
  const uint b = get_group_id(0), r = get_group_id(1), lane = get_sub_group_local_id();
  const size_t at = (size_t)r * HIDDEN + b * RB;
  const float sc = rot_block_q64(xf + at, xqr + at, lane);
  if ((lane & 7u) == 0u) xsr[(size_t)r * (HIDDEN / 64) + 2u * b + (lane >> 3)] = sc;
}
#else
__attribute__((reqd_work_group_size(SG, 1, 1))) __attribute__((intel_reqd_sub_group_size(SG)))
__kernel void q4_rot_x(__global const ushort* restrict x, __global ushort* restrict x_rot) {
  const uint b = get_group_id(0), r = get_group_id(1), lane = get_sub_group_local_id();
  const size_t at = (size_t)r * HIDDEN + b * RB;
  rot_block(x + at, x_rot + at, lane);
}
#endif
#endif

#ifdef ROT_H
#if !defined(INTER) || !defined(ROT_ROWS)
#error "q4_rot_h: INTER and ROT_ROWS"
#endif
#if ROT_ROWS == 0 && (!defined(MOE_K) || !defined(M))
#error "q4_rot_h ROT_ROWS 0: MOE_K and M (h is [M][MOE_K + 1][INTER])"
#endif
#ifndef ROT_TP
#define ROT_TP 0
#endif
#if ROT_Q64 && (!ROT_TP || ROT_ROWS != 1)
#error "q4_rot_h_quant: a tp card's prompt rows (ROT_TP 1, ROT_ROWS 1)"
#endif
#if ROT_ROWS == 0
#define ROT_ROW() ((size_t)get_group_id(2) * (MOE_K + 1) + get_group_id(1))
#define ROT_BOX_ROW() ((size_t)get_group_id(2) * MOE_K + get_group_id(1))
#define HDR_ARG
#define ROT_SKIP() false
#else
#define ROT_ROW() ((size_t)get_group_id(1))
#define ROT_BOX_ROW() ((size_t)get_group_id(1))
#define HDR_ARG , __global const uint* restrict hdr
#define ROT_SKIP() (get_group_id(1) >= hdr[1])   /* uniform: a shared-expert row or past the routed rows */
#endif

#if !ROT_TP
#if INTER % RB != 0
#error "q4_rot_h: INTER whole blocks of 128 on one card"
#endif
__attribute__((reqd_work_group_size(SG, 1, 1))) __attribute__((intel_reqd_sub_group_size(SG)))
__kernel void q4_rot_h(__global ushort* restrict h HDR_ARG) {
  if (ROT_SKIP()) return;
  const uint b = get_group_id(0), lane = get_sub_group_local_id();
  __global ushort* p = h + ROT_ROW() * INTER + b * RB;
  rot_block(p, p, lane);
}
#else
#if INTER != 320
#error "q4_rot_h ROT_TP: a card's half of a 640-wide expert (two whole blocks and half of the block across the cut)"
#endif
#define TP_MROWS 8   /* tp_wire.h's counters: unused here (tp_mail.h has no call numbers) */
#ifndef M
#define M 1          /* the prompt pass's form (ROT_ROWS 1) has no list rows; tp_wire.h's tp_next reads M */
#endif
#include "tp_wire.h"
#include "tp_mail.h"
// rank 0: whole blocks at local 0 and 128, the half block's lower 64 at local 256; rank 1: the upper 64 at local 0,
// whole blocks at 64 and 192. box_at: the first box word of this call (0 in both passes).
__attribute__((reqd_work_group_size(SG, 1, 1))) __attribute__((intel_reqd_sub_group_size(SG)))
#if ROT_Q64
__kernel void q4_rot_h_quant(__global const float* restrict h HDR_ARG, __global uchar* restrict hq,
                             __global float* restrict hs, __global uint* peer_box, __global uint* box,
                             __global uint* state, uint spin_limit, uint rank, uint box_at) {
  if (ROT_SKIP()) return;   // both cards route alike: the same rows skip on both
  const uint b = get_group_id(0), lane = get_sub_group_local_id();
  const size_t rr = ROT_ROW();
  __global const float* row = h + rr * INTER;
  __global float* srow = hs + (rr / 8u) * (INTER / 64) * 8u + rr % 8u;   // the row's scale of group g at srow[8 g]
  if (b < 2) {   // a whole block: uniform across the sub-group
    const uint c0 = rank == 0u ? b * RB : 64u + b * RB;
    const float sc = rot_block_q64(row + c0, hq + rr * INTER + c0, lane);
    if ((lane & 7u) == 0u) srow[8u * (c0 / 64u + (lane >> 3))] = sc;
    return;
  }
  const uint c0 = rank == 0u ? 256u : 0u;
  __global const float* p = row + c0;
  float v[4];
  vstore4(vload4(lane, p), 0, v);
#else
__kernel void q4_rot_h(__global ushort* restrict h HDR_ARG, __global uint* peer_box, __global uint* box,
                       __global uint* state, uint spin_limit, uint rank, uint box_at) {
  if (ROT_SKIP()) return;   // both cards route alike: the same rows skip on both
  const uint b = get_group_id(0), lane = get_sub_group_local_id();
  __global ushort* row = h + ROT_ROW() * INTER;
  if (b < 2) {   // a whole block: uniform across the sub-group
    __global ushort* p = row + (rank == 0u ? b * RB : 64u + b * RB);
    rot_block(p, p, lane);
    return;
  }
  __global ushort* p = row + (rank == 0u ? 256u : 0u);
  float v[4];
  const ushort4 in = vload4(lane, p);
  v[0] = bf16f(in.s0); v[1] = bf16f(in.s1); v[2] = bf16f(in.s2); v[3] = bf16f(in.s3);
#endif
  for (uint s = 1; s < 4; s <<= 1)   // strides 1, 2 in the lane; 4 .. 32 across lanes
    for (uint i = 0; i < 4; ++i)
      if ((i & s) == 0) {
        const float a = v[i], c = v[i + s];
        v[i] = a + c;
        v[i + s] = a - c;
      }
  fwht_cross(v, 4, lane, SG);
  const size_t at = (size_t)box_at + ROT_BOX_ROW() * 64 + lane * 4;
  for (uint i = 0; i < 4; ++i) mail_put(peer_box + at + i, v[i]);
  const float2 o01 = mail_take2(box, at, at + 1, state, spin_limit, (uint)at);
  const float2 o23 = mail_take2(box, at + 2, at + 3, state, spin_limit, (uint)(at + 2));
  const float o[4] = {o01.x, o01.y, o23.x, o23.y};
#if !ROT_Q64
  ushort4 out;
#endif
  // the stride-64 stage: card 0 holds the lower index (A + B), card 1 the upper (A - B), A card 0's values
  float w[4];
  for (uint i = 0; i < 4; ++i) w[i] = rank == 0u ? v[i] + o[i] : o[i] - v[i];
#if ROT_Q64
  // the card's 64 values are one group
  float m = 0.0f;
  for (uint i = 0; i < 4; ++i) {
    w[i] = w[i] * RSCALE;
    m = fmax(m, fabs(w[i]));
  }
  m = sub_group_reduce_max(m);
  const float inv = m > 0.0f ? 127.0f / m : 0.0f;
  char4 out;
  out.s0 = convert_char_sat_rte(w[0] * inv); out.s1 = convert_char_sat_rte(w[1] * inv);
  out.s2 = convert_char_sat_rte(w[2] * inv); out.s3 = convert_char_sat_rte(w[3] * inv);
  vstore4(as_uchar4(out), lane, hq + rr * INTER + c0);
  if (lane == 0u) srow[8u * (c0 / 64u)] = m / 127.0f;
#else
  out.s0 = rne_bf16(w[0] * RSCALE); out.s1 = rne_bf16(w[1] * RSCALE);
  out.s2 = rne_bf16(w[2] * RSCALE); out.s3 = rne_bf16(w[3] * RSCALE);
  vstore4(out, lane, p);
#endif
}
#endif
#endif
