#pragma once
// d1's `media.resampled` restated: a clip's channels averaged to mono, then resampled to the feature extractor's
// 16 kHz with torchaudio's default filter (a Hann-windowed sinc over 6 zero crossings, cut at 0.99 of the lower
// Nyquist, one filter a phase of the reduced ratio), as d1 builds it in torch.
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "audio/decode.h"

namespace audio {

inline constexpr uint32_t kTargetRate = 16000;
// The largest input step `old` of a rate's reduced ratio to 16 kHz (rate / gcd) this server resamples: each output
// sample costs about `old` + 12 x rate / 16 kHz products and the filter holds `new` x that many taps, so a rate prime
// to 16,000 (44,099 Hz: old 44,099, 706 M taps) is refused. Every common rate is far inside: 44.1, 22.05, 11.025 and
// 88.2 kHz have old 441, 48 and 96 kHz 3 and 6.
inline constexpr uint32_t kMaxResampleStep = 1000;

// The channels averaged as d1 averages them (numpy's float32 mean over the channel axis: summed in channel order
// from 0, then divided by the channel count); a mono clip's samples as they are.
std::vector<float> mono(const Clip& clip);

// The output length d1 keeps: ceil(new x n / old) of the reduced ratio.
size_t resampled_length(size_t n, uint32_t rate, uint32_t target = kTargetRate);

// `samples` at `rate` -> `target` with d1's filter: the taps built in fp32 exactly as d1 builds them (the same
// arange values, clamp, cos^2 window, sin(t) / t with 1 at 0), applied as its strided convolution (each output a sum
// over the taps in double, rounded to fp32 once: torch's fp32 sum differs from it in the last bits). `rate` ==
// `target`: the samples unchanged. Refused when the reduced ratio's step passes kMaxResampleStep.
std::vector<float> resample(std::span<const float> samples, uint32_t rate, uint32_t target = kTargetRate);

// mono, then resample to 16 kHz: what d1's processor reads from a clip.
std::vector<float> to_16k(const Clip& clip);

}  // namespace audio
