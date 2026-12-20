// vis_embed_pos - the patch embedding's epilogue and the position embedding, in one pass over a chunk of patches.
//
// The patch embed (Qwen: a Conv3d with kernel = stride = (2, 16, 16); Inkling: a bias-free Linear of a 20 x 20 patch)
// is a Linear of each patch's values, run by pf_gemm; the fp32 sums arrive in C. Then, per element:
//   h   = bf16(C + bias)                                  the embed's bf16 output
//   pos = bf16(w0 p0 + w1 p1 + w2 p2 + w3 p3)             the SIDE x SIDE learned table, bilinearly resampled to the
//                                                         image's grid: p_i bf16 table rows, w_i fp32 products of the
//                                                         two axes' hat weights, summed in fp32 in tap order (h0 w0,
//                                                         h0 w1, h1 w0, h1 w1)
//   x   = bf16(h + pos)
// as transformers' get_vision_interpolation_indices_and_weights does it. The patches come in the processor's order:
// 2 x 2 merge blocks, a block's four patches adjacent, the blocks in raster order, the whole frame repeated t times.
// A patch's grid position is decoded from its index; per axis, with i the index and n the grid's size along it:
//   align_corners (Qwen, SIDE 48): src = i * (SIDE - 1) / max(n - 1, 1) in fp32 (the product first, then a correctly
//   rounded divide)
//   HALF_PIXEL (Inkling, SIDE 32, align_corners = False): src = (i + 0.5) * SIDE / n - 0.5 in fp32, op by op
// then taps floor(src) and floor(src) + 1 clamped to [0, SIDE - 1], weights 1 - |src - floor(src) - tap offset| clamped
// at 0. With CLS = 1 the image's sequence has one extra row in front of its patches (Inkling's class token, which the
// host writes): patch p is stored at row p + 1.
//
// Defines (Qwen's values are the defaults): HIDDEN (a multiple of 128), SIDE, HALF_PIXEL, CLS.
//
// Grid: (patches in the chunk, 1, 1) work-groups of 128 work-items, HIDDEN / 128 columns each at stride 128. `C` is the
// chunk's [patches][ldc] fp32, `first` the image's patch index of the chunk's first row, `x` [rows of the image]
// [HIDDEN].
#pragma OPENCL FP_CONTRACT OFF
#include "bf16.h"

#ifndef HIDDEN
#define HIDDEN 1152
#endif
#ifndef SIDE
#define SIDE 48
#endif
#ifndef HALF_PIXEL
#define HALF_PIXEL 0
#endif
#ifndef CLS
#define CLS 0
#endif
#define WG 128
#define PER (HIDDEN / WG)

// the two taps and weights of grid index `i` of `size` along one axis
inline void axis_taps(uint i, uint size, uint* tap, float* wt) {
#if HALF_PIXEL
  const float src = ((float)i + 0.5f) * (float)SIDE / (float)size - 0.5f;
#else
  const float src = (float)i * (float)(SIDE - 1) / (float)max(size - 1, 1u);
#endif
  const float fl = floor(src);
  for (uint o = 0; o < 2; ++o) {
    tap[o] = (uint)clamp((int)fl + (int)o, 0, SIDE - 1);
    wt[o] = max(1.0f - fabs((src - fl) - (float)o), 0.0f);
  }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void vis_embed_pos(__global const float* restrict C, uint ldc, __global const ushort* restrict bias,
                            __global const ushort* restrict pos, __global ushort* restrict x, uint first,
                            uint grid_h, uint grid_w) {
  const uint lid = get_local_id(0);
  const uint r = get_group_id(0);
  const uint p = first + r;
  const uint within = p % (grid_h * grid_w);
  const uint bw = grid_w / 2;
  const uint row = (within / (4 * bw)) * 2 + (within / 2) % 2;
  const uint col = ((within / 4) % bw) * 2 + within % 2;
  uint ht[2], wtp[2];
  float hw[2], ww[2];
  axis_taps(row, grid_h, ht, hw);
  axis_taps(col, grid_w, wtp, ww);
  for (uint i = 0; i < PER; ++i) {
    const uint c = lid + i * WG;
    const float h = bf16f(rne_bf16(C[(size_t)r * ldc + c] + bf16f(bias[c])));
    float s = 0.0f;
    for (uint a = 0; a < 2; ++a)
      for (uint b = 0; b < 2; ++b)
        s += bf16f(pos[(size_t)(ht[a] * SIDE + wtp[b]) * HIDDEN + c]) * (hw[a] * ww[b]);
    x[(size_t)(p + CLS) * HIDDEN + c] = rne_bf16(h + bf16f(rne_bf16(s)));
  }
}
