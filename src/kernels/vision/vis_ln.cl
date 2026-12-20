// vis_ln - LayerNorm over one HIDDEN-wide row (a multiple of 128; 1152 unless built otherwise), bf16 in, bf16 out: the
// Qwen vision tower's norm1 / norm2 of every block and its patch merger's norm (nn.LayerNorm(1152, eps 1e-6), affine
// with a bias), and with HIDDEN=1024 EPS=1e-5f Inkling's ln_pre and every block's ln_1 / ln_2. One work-group of 128
// work-items a row, HIDDEN / 128 elements each, at stride 128 so a sub-group's loads are contiguous.
//
// torch's LayerNorm on bf16 computes in fp32 and rounds once: mean and variance of the fp32 row (two passes, the
// variance of x - mean), rstd = 1 / sqrt(var + eps), y = (x - mean) * rstd * w + b, then rne to bf16. This kernel
// does the same in the same order; the sums are a pairwise tree over the work-items instead of torch's serial
// chunks, which moves a result by one fp32 ulp at most, below bf16's resolution except at a rounding tie
// (docs/12-kernels.md, "Vision tower kernels").
//
// Grid: (rows, 1, 1) work-groups; `x` and `y` are [rows][HIDDEN] bf16 and different buffers (both are restrict: it
// never runs in place).
#pragma OPENCL FP_CONTRACT OFF
#include "bf16.h"

#ifndef HIDDEN
#define HIDDEN 1152
#endif
#ifndef EPS
#define EPS 1e-6f
#endif
#define WG 128
#define PER (HIDDEN / WG)   // 9 at 1152, 8 at 1024

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void vis_ln(__global const ushort* restrict x, __global const ushort* restrict w,
                     __global const ushort* restrict b, __global ushort* restrict y) {
  __local float red[WG];
  const uint lid = get_local_id(0);
  const size_t row = (size_t)get_group_id(0) * HIDDEN;
  float v[PER];
  float s = 0.0f;
  for (uint i = 0; i < PER; ++i) {
    v[i] = bf16f(x[row + lid + i * WG]);
    s += v[i];
  }
  red[lid] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint o = WG / 2; o > 0; o >>= 1) {
    if (lid < o) red[lid] += red[lid + o];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float mean = red[0] / (float)HIDDEN;
  barrier(CLK_LOCAL_MEM_FENCE);
  float q = 0.0f;
  for (uint i = 0; i < PER; ++i) {
    const float d = v[i] - mean;
    q += d * d;
  }
  red[lid] = q;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint o = WG / 2; o > 0; o >>= 1) {
    if (lid < o) red[lid] += red[lid + o];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float rstd = 1.0f / sqrt(red[0] / (float)HIDDEN + EPS);
  for (uint i = 0; i < PER; ++i) {
    const uint c = lid + i * WG;
    y[row + c] = rne_bf16((v[i] - mean) * rstd * bf16f(w[c]) + bf16f(b[c]));
  }
}
