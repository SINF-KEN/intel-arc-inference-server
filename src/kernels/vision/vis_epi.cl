// vis_epi - the epilogues of the vision tower's GEMMs: the fp32 sums pf_gemm leaves in C, the bias, and what the
// reference does after the Linear, each ending in one bf16 store. A Linear's output is bf16 in the reference (the
// accumulate is fp32, the bias is added in fp32 and the result rounded once), so every variant starts
// h = bf16(C + bias) and rounds where the reference rounds:
//
//   EPI 0  y = h                                   the merger's last Linear (features out)
//   EPI 1  y = bf16(y + h)                         the residual add after attn.proj and linear_fc2, in place in y
//   EPI 2  y = bf16(gelu_tanh(h))                  linear_fc1's activation (gelu_pytorch_tanh)
//   EPI 3  y = bf16(gelu_erf(h))                   the merger's nn.GELU() (exact, erf); Inkling's every GELU
//   EPI 4  y = bf16(y + bf16(gamma * h))           Inkling's layer-scaled residual after out_proj and c_proj: the
//                                                  scaled branch is a bf16 of its own (`gamma`, bf16 [ncols], the
//                                                  extra last argument of this form)
//   EPI 5  y = bf16(silu(h))                       the 1x1 convolutions of d1-Omni-2B's audio downsampler (lin_mid,
//                                                  lin_end): bias, then SiLU, h / (1 + exp(-h)) in fp32 from the
//                                                  bf16 h
//
// A Linear without a bias (Inkling's patch embed and projector) is run with a zero bias vector: adding +0 leaves the
// fp32 sum as it is.
//
// GELU in torch on bf16 is computed in fp32 from the bf16 h and rounded once. The tanh form is
// 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))); the erf form 0.5 x (1 + erf(x / sqrt(2))). Both are 0 at 0, which
// the MLP relies on: linear_fc1's output is padded from 4304 to 4320 columns with zero weights and zero bias, so the
// padded activations are exact zeros and linear_fc2's zero weight columns see zeros.
//
// Grid: (rows, 1, 1) work-groups of 256; a row's `ncols` columns are walked at stride 256. C is [rows][ldc] fp32
// (rows the chunk's), `bias` is bf16 [ncols] (zero past the Linear's width), y is [rows][ldy] bf16.
#pragma OPENCL FP_CONTRACT OFF
#include "bf16.h"

#ifndef EPI
#error "vis_epi: EPI must be defined (0 bias, 1 residual, 2 gelu tanh, 3 gelu erf, 4 scaled residual, 5 silu)"
#endif
#define WG 256
#if EPI == 4
#define GAMMA_ARG , __global const ushort* restrict gamma
#else
#define GAMMA_ARG
#endif

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void vis_epi(__global const float* restrict C, uint ldc, __global const ushort* restrict bias,
                      __global ushort* restrict y, uint ldy, uint ncols GAMMA_ARG) {
  const uint lid = get_local_id(0);
  const size_t r = get_group_id(0);
  for (uint c = lid; c < ncols; c += WG) {
    const float h = bf16f(rne_bf16(C[r * ldc + c] + bf16f(bias[c])));
#if EPI == 0
    y[r * ldy + c] = rne_bf16(h);
#elif EPI == 1
    y[r * ldy + c] = rne_bf16(bf16f(y[r * ldy + c]) + h);
#elif EPI == 2
    const float t = 0.7978845608028654f * (h + 0.044715f * h * h * h);
    y[r * ldy + c] = rne_bf16(0.5f * h * (1.0f + tanh(t)));
#elif EPI == 3
    y[r * ldy + c] = rne_bf16(0.5f * h * (1.0f + erf(h * 0.7071067811865476f)));
#elif EPI == 4
    y[r * ldy + c] = rne_bf16(bf16f(y[r * ldy + c]) + bf16f(rne_bf16(bf16f(gamma[c]) * h)));
#else
    y[r * ldy + c] = rne_bf16(h / (1.0f + exp(-h)));
#endif
  }
}
