// pf_rotq.h - the rotation and quantisation of an int8 prompt-pass operand in a sub-group's registers, shared by
// every kernel that makes one: the quantisers that read a row (pf_int8.cl's pf_quant_had) and the producers that end
// in it (pf_had.h's pf_had_quant and its users). tests/kernels/rotq_ref.h is the CPU reference, bit for bit.
//
// Layout: lane l's v[j] is element 16 j + l of the sub-group's NJ x 16 values (NJ = 8, 16 or 64: a 128-, 256- or
// 1024-point block). The Sylvester FWHT over the natural index, strides ascending: 1, 2, 4, 8 are lane shuffles,
// 16 .. 8 NJ register butterflies over j (the lower index a + c, the upper a - c) - the order does not depend on the
// layout, so every kernel's words and scales are the reference's. A block split over sub-groups runs its upper
// strides through SLM (pf_had.h's pf_had_quant_split).
//
// The signs are a multiply by the fp32 sign vector before rq_fwht (exact). No function here holds a multiply whose
// result feeds an add, so contraction cannot move a rounding inside them; a caller whose value's last operation is
// not the sign multiply builds with FP_CONTRACT OFF.
//
// RQ_DUMP (test builds only, never a production binary): a kernel that rotates a value it computed takes one more
// pointer argument, last, `__global float* dump`, and writes there the fp32 value of each element before the signs
// (the value the rotation starts from) at [row][K] - the byte test's input to the reference.
#ifndef B70_PF_ROTQ_H
#define B70_PF_ROTQ_H

// The lane-shuffle butterfly stage: lane l keeps v + o, or o - v where bit h of l is set. FWHT_FMA 1 issues it
// as one fma(v, +-1, o): v x +-1 is exact, so the single rounding is the add's or the subtract's own and every
// value is the select form's bytes (o - v and o + (-v) round alike, 0 included).
#ifndef FWHT_FMA
#define FWHT_FMA 0
#endif
#if FWHT_FMA
#define PF_BFLY(v, o, neg, sh) fma((v), (sh), (o))
#else
#define PF_BFLY(v, o, neg, sh) ((neg) ? ((o) - (v)) : ((v) + (o)))
#endif

// The block's scale after the FWHT: 1 / sqrt(block) for H_1024 and H_256; the int3 experts' H_128 is
// sqrt(2) / 16 rounded once (their export's).
#define RQ_SCALE_1024 (1.0f / 32)
#define RQ_SCALE_256 (1.0f / 16)
#define RQ_SCALE_INT3 0x1.6a09e6p-4f

// The whole FWHT over the sub-group's 16 nj values: strides 1, 2, 4, 8 by lane shuffles, then 16 .. 8 nj in the
// registers (hj = 1 .. nj / 2 over j), ascending.
__attribute__((always_inline)) inline void rq_fwht(__private float* v, uint nj) {
  const uint l = get_sub_group_local_id();
#pragma unroll
  for (uint h = 1u; h < 16u; h <<= 1) {
#if FWHT_FMA
    const float sh = (l & h) ? -1.0f : 1.0f;
#endif
#pragma unroll
    for (uint j = 0; j < nj; ++j) {
      const float o = sub_group_shuffle_xor(v[j], h);
      v[j] = PF_BFLY(v[j], o, l & h, sh);
    }
  }
#pragma unroll
  for (uint hj = 1u; hj < nj; hj <<= 1) {
#pragma unroll
    for (uint j = 0; j < nj; ++j) {
      if ((j & hj) == 0u) {
        const float a = v[j], c = v[j + hj];
        v[j] = a + c;
        v[j + hj] = a - c;
      }
    }
  }
}

// v[j] = v[j] x c: one multiply a value
__attribute__((always_inline)) inline void rq_scale(__private float* v, uint nj, float c) {
#pragma unroll
  for (uint j = 0; j < nj; ++j) v[j] = v[j] * c;
}

// The sub-group's max |v|: fmax from 0.0f over each lane's values, then over the lanes
__attribute__((always_inline)) inline float rq_amax(__private const float* v, uint nj) {
  float amax = 0.0f;
#pragma unroll
  for (uint j = 0; j < nj; ++j) amax = fmax(amax, fabs(v[j]));
  return sub_group_reduce_max(amax);
}

// One scale a row: s = amax / 127.0f over the row (the caller's, across its sub-groups: each sub-group's rq_amax
// into SLM, one barrier, fmax in index order from 0.0f), iv = s == 0.0f ? 0.0f : 1.0f / s. The int8 words
// (round to nearest even, saturated) of the sub-group's values into dst, element 16 j + l at dst[16 j + l].
__attribute__((always_inline)) inline void rq_store_row(__private const float* v, uint nj, float iv,
                                                        __global uchar* dst) {
#pragma unroll
  for (uint r = 0; r < nj / 8u; ++r) {
    uchar8 o;
    o.s0 = (uchar)convert_char_sat_rte(v[8u * r + 0u] * iv);
    o.s1 = (uchar)convert_char_sat_rte(v[8u * r + 1u] * iv);
    o.s2 = (uchar)convert_char_sat_rte(v[8u * r + 2u] * iv);
    o.s3 = (uchar)convert_char_sat_rte(v[8u * r + 3u] * iv);
    o.s4 = (uchar)convert_char_sat_rte(v[8u * r + 4u] * iv);
    o.s5 = (uchar)convert_char_sat_rte(v[8u * r + 5u] * iv);
    o.s6 = (uchar)convert_char_sat_rte(v[8u * r + 6u] * iv);
    o.s7 = (uchar)convert_char_sat_rte(v[8u * r + 7u] * iv);
    intel_sub_group_block_write_uc8(dst + r * 128u, o);
  }
}

// One scale a group of 64 consecutive values: group t is j in [4 t, 4 t + 4) over the 16 lanes; m = the group's
// max |v| (fmax from 0.0f), inv = m > 0.0f ? 127.0f / m : 0.0f, the words as rq_store_row's with inv, the scale
// m / 127.0f into s[t s_stride].
__attribute__((always_inline)) inline void rq_store_g64(__private const float* v, uint nj, __global uchar* dst,
                                                        __global float* s, uint s_stride) {
  const uint l = get_sub_group_local_id();
#pragma unroll
  for (uint r = 0; r < nj / 8u; ++r) {
    float inv[2];
#pragma unroll
    for (uint t = 0; t < 2u; ++t) {
      float m = 0.0f;
#pragma unroll
      for (uint q = 0; q < 4u; ++q) m = fmax(m, fabs(v[8u * r + 4u * t + q]));
      m = sub_group_reduce_max(m);
      inv[t] = m > 0.0f ? 127.0f / m : 0.0f;
      if (l == 0u) s[(2u * r + t) * s_stride] = m / 127.0f;
    }
    uchar8 o;
    o.s0 = (uchar)convert_char_sat_rte(v[8u * r + 0u] * inv[0]);
    o.s1 = (uchar)convert_char_sat_rte(v[8u * r + 1u] * inv[0]);
    o.s2 = (uchar)convert_char_sat_rte(v[8u * r + 2u] * inv[0]);
    o.s3 = (uchar)convert_char_sat_rte(v[8u * r + 3u] * inv[0]);
    o.s4 = (uchar)convert_char_sat_rte(v[8u * r + 4u] * inv[1]);
    o.s5 = (uchar)convert_char_sat_rte(v[8u * r + 5u] * inv[1]);
    o.s6 = (uchar)convert_char_sat_rte(v[8u * r + 6u] * inv[1]);
    o.s7 = (uchar)convert_char_sat_rte(v[8u * r + 7u] * inv[1]);
    intel_sub_group_block_write_uc8(dst + r * 128u, o);
  }
}

#endif  // B70_PF_ROTQ_H
