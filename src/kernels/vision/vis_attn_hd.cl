// vis_attn_hd - the vision tower's attention for a head size other than vis_attn's 72, as a define: softmax(q k^T /
// sqrt(HD)) v over ONE segment of rows (the patches of a frame, with Inkling's class token in front of them), no mask,
// fp32 accumulation, a flash-style online softmax. Built with HD=64 (vis_attn_hd64), the reference
// tests/runtime/vis_flash_attn_test.cc and tools/probe/inkling_vision_pocl.py compare vis_flash_attn_hd64, the kernel
// Inkling's tower launches, with. It is vis_attn's algorithm line for line with HD and HEADS defines in place of the
// constants 72 and 16; vis_attn.cl keeps its constants and its own binary. Plain OpenCL C: no sub-group, DPAS or other
// Intel extension, so tools/probe/inkling_vision_pocl.py runs this very source on the CPU against transformers'
// attention.
//
// Work split. A work-group owns one head and QB = 64 consecutive query rows of one segment, one query a work-item: its
// q (HD floats) and its output accumulator (HD floats) live in registers (the binary asks for 256 registers a
// thread). The keys and values of the head are walked KB = 32 rows at a time: the work-group loads the tile (bf16
// widened to fp32) into local memory, then every work-item reads the same K row / V row at the same time (a broadcast,
// 16-byte loads), so a local load feeds 4 FMAs. Per tile and query: 32 scores, the tile's maximum, one rescale of the
// accumulator (exp2(m_old - m_new)), then 32 x (exp2, HD FMAs). The scores are scaled by scale * log2(e) once so every
// exponential is exp2.
//
// Rounding. Scores, softmax weights, the running sum and the accumulator are fp32; the weights are not rounded to bf16
// before p v (torch's flash kernels do round them; keeping them fp32 is the more accurate of the two and the
// difference is below the bf16 noise the output is rounded to). The output is acc / sum, rne to bf16.
//
// Layout. `qkv` is vis_qkv's bf16 [3][HEADS][rows_total][HD]; `seg0` is the first row of the segment in it and
// `seg_len` its length; `out` is bf16 [rows_total][HEADS * HD] (column head * HD + d, the layout the output projection
// reads). Grid: (ceil(seg_len / 64), HEADS, 1) work-groups of 64, one launch a segment. A key past the segment's end
// is a zero row with score -inf; a query past the end computes and stores nothing.
//
// Defines: HD (a multiple of 4, the head size) and HEADS (16 unless given).
#include "bf16.h"

#ifndef HD
#error "vis_attn_hd: HD (the head size) must be defined"
#endif
#ifndef HEADS
#define HEADS 16
#endif
#define HD4 (HD / 4)
#define QB 64
#define KB 32
#define HIDDEN (HEADS * HD)

__attribute__((reqd_work_group_size(QB, 1, 1)))
__kernel void vis_attn_hd(__global const ushort* restrict qkv, __global ushort* restrict out, uint seg0,
                          uint seg_len, uint rows_total, float scale_log2) {
  __local float4 ks[KB * HD4];
  __local float4 vs[KB * HD4];
  const uint lid = get_local_id(0);
  const uint head = get_group_id(1);
  const size_t plane = (size_t)rows_total * HD;
  __global const ushort* qh = qkv + head * plane;
  __global const ushort* kh = qkv + (HEADS + head) * plane;
  __global const ushort* vh = qkv + (2 * HEADS + head) * plane;

  const uint qi = get_group_id(0) * QB + lid;
  const bool live = qi < seg_len;
  float q[HD], acc[HD];
  {
    __global const ushort* qrow = qh + (size_t)(seg0 + (live ? qi : 0)) * HD;
#pragma unroll
    for (uint d = 0; d < HD; ++d) {
      q[d] = bf16f(qrow[d]);
      acc[d] = 0.0f;
    }
  }
  float m = -INFINITY, l = 0.0f;

  for (uint k0 = 0; k0 < seg_len; k0 += KB) {
    barrier(CLK_LOCAL_MEM_FENCE);
    // the tile: KB rows of HD bf16 = HD / 2 words, each K and V word widened to two floats
    for (uint w = lid; w < KB * HD / 2; w += QB) {
      const uint kr = w / (HD / 2), kc = w % (HD / 2);
      float2 kv = (float2)(0.0f), vv = (float2)(0.0f);
      if (k0 + kr < seg_len) {
        const size_t o = (size_t)(seg0 + k0 + kr) * HD + 2 * kc;
        const uint kw = ((__global const uint*)(kh + o))[0], vw = ((__global const uint*)(vh + o))[0];
        kv = (float2)(as_float(kw << 16), as_float(kw & 0xFFFF0000u));
        vv = (float2)(as_float(vw << 16), as_float(vw & 0xFFFF0000u));
      }
      ((__local float2*)ks)[w] = kv;
      ((__local float2*)vs)[w] = vv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float s[KB];
    float tmax = -INFINITY;
#pragma unroll
    for (uint j = 0; j < KB; ++j) {
      float dot = 0.0f;
#pragma unroll
      for (uint d4 = 0; d4 < HD4; ++d4) {
        const float4 kk = ks[j * HD4 + d4];
        dot = fma(q[4 * d4], kk.x, dot);
        dot = fma(q[4 * d4 + 1], kk.y, dot);
        dot = fma(q[4 * d4 + 2], kk.z, dot);
        dot = fma(q[4 * d4 + 3], kk.w, dot);
      }
      s[j] = (k0 + j < seg_len) ? dot * scale_log2 : -INFINITY;
      tmax = fmax(tmax, s[j]);
    }
    const float mn = fmax(m, tmax);
    const float alpha = exp2(m - mn);
    l *= alpha;
#pragma unroll
    for (uint d = 0; d < HD; ++d) acc[d] *= alpha;
#pragma unroll
    for (uint j = 0; j < KB; ++j) {
      const float pj = exp2(s[j] - mn);
      l += pj;
#pragma unroll
      for (uint d4 = 0; d4 < HD4; ++d4) {
        const float4 vv = vs[j * HD4 + d4];
        acc[4 * d4] = fma(pj, vv.x, acc[4 * d4]);
        acc[4 * d4 + 1] = fma(pj, vv.y, acc[4 * d4 + 1]);
        acc[4 * d4 + 2] = fma(pj, vv.z, acc[4 * d4 + 2]);
        acc[4 * d4 + 3] = fma(pj, vv.w, acc[4 * d4 + 3]);
      }
    }
    m = mn;
  }

  if (live) {
    const float inv = 1.0f / l;
    __global ushort* orow = out + (size_t)(seg0 + qi) * HIDDEN + head * HD;
#pragma unroll
    for (uint d = 0; d < HD; ++d) orow[d] = rne_bf16(acc[d] * inv);
  }
}
