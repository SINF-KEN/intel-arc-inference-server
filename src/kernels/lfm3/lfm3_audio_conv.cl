// lfm3_audio_conv.cl - the 3x3 stride-2 convolutions of d1-Omni-2B's audio downsampler (Conv2d kernel 3, stride 2,
// padding 1 over (mel, time)): conv_in (one input channel -> CH, bias, SiLU) and the depthwise conv_mid / conv_end
// (CH -> CH, bias, no activation). The maps are time-major, channels innermost.
//
//   lfm3_audio_conv(in, taps, bias, out, t0, in0, T, F)   grid (F / 2, rows out), WG CH; work-item = channel c of
//                                                          (out row r, out mel bin fo)
//     in    bf16 [rows in][F]        IN_CH 1: the log-mel features, one frame's F mel bins contiguous
//           bf16 [rows in][F][CH]    IN_CH CH: the map before
//     taps  fp32 [9][CH]             the weights (bf16 values), tap-major: tap 3 i + j is mel tap i, time tap j (the
//                                    checkpoint's [CH][1][3][3], transposed: one tap's channels contiguous)
//     bias  fp32 [CH]                bf16 values
//     out   bf16 [rows out][F / 2][CH]
//     t0    the clip's output row that `out` row 0 is; in0 the clip's input row that `in` row 0 is; T the clip's
//           input rows; F the input's mel bins (even)
//
//   acc = Σ_{i = 0..2} Σ_{j = 0..2} in[2 to - 1 + j][2 fo - 1 + i] · taps[3 i + j][c]     to = t0 + r
//         fp32, the mel tap i outer and the time tap j inner, both ascending: each product rounded to fp32, then
//         added (no fused multiply-add) - d1's GPU form of these convolutions (its `shifted_sum2d`)
//   h   = rne(acc + bias[c])                                 one bf16 rounding
//   out = SILU ? rne(h / (1 + exp(-h))) : h                  the SiLU in fp32 from the bf16 h, rounded once
//
// **Padding and chunks.** A tap outside the clip - mel bin -1, input row -1, input rows T and above - is the
// convolution's zero padding and adds nothing (a product with +0 added to a sum that starts at +0). Every other tap
// reads `in` row (2 to - 1 + j) - in0: a chunk of a long clip passes the rows its outputs read (its halo) with in0
// and t0, and gets the bytes of the whole clip's run - no chunk edge is padded.
#pragma OPENCL FP_CONTRACT OFF
#if !defined(CH) || !defined(IN_CH)
#error "lfm3_audio_conv: CH (channels, the work-group) and IN_CH (1, or CH: depthwise) must be defined"
#endif
#if IN_CH != 1 && IN_CH != CH
#error "lfm3_audio_conv: IN_CH is 1 (one input channel) or CH (depthwise)"
#endif
#ifndef SILU
#define SILU 0
#endif

#include "bf16.h"
// the bf16 words by the hardware fp32 -> bf16 convert (round to nearest even)
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)

__attribute__((reqd_work_group_size(CH, 1, 1)))
__kernel void lfm3_audio_conv(__global const ushort* restrict in, __global const float* restrict taps,
                              __global const float* restrict bias, __global ushort* restrict out, uint t0, uint in0,
                              uint T, uint F) {
  const uint c = get_local_id(0);
  const uint fo = get_group_id(0);
  const uint r = get_group_id(1);
  const uint to = t0 + r;
  float acc = 0.0f;
  for (uint i = 0; i < 3; ++i) {
    if (2 * fo + i < 1) continue;                            // mel bin -1
    const uint fi = 2 * fo + i - 1;
    for (uint j = 0; j < 3; ++j) {
      if (2 * to + j < 1 || 2 * to + j - 1 >= T) continue;   // input row -1, or past the clip's end
      const size_t at = (size_t)(2 * to + j - 1 - in0) * F + fi;
#if IN_CH == 1
      const float x = bf16f(in[at]);
#else
      const float x = bf16f(in[at * CH + c]);
#endif
      const float p = x * taps[(3 * i + j) * CH + c];
      acc = acc + p;
    }
  }
  const float h = bf16f(rne_bf16(acc + bias[c]));
#if SILU
  out[((size_t)r * (F / 2) + fo) * CH + c] = rne_bf16(h / (1.0f + exp(-h)));
#else
  out[((size_t)r * (F / 2) + fo) * CH + c] = rne_bf16(h);
#endif
}
