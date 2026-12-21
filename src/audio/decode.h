#pragma once
// Audio clips for d1-Omni-2B's audio encoder: a request's bytes (WAV, MP3, FLAC) or decoded samples -> interleaved
// fp32 samples at the clip's own rate, every limit checked before the samples are held. Hostile input (lying sizes,
// absurd rates and block aligns, endless streams) is refused with a reason a client can read, never allocated past
// the caps below.
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace audio {

// A clip refused: what() is the reason, for the route's 400.
struct Refused : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

inline constexpr double kMaxClipSeconds = 600;         // one clip, at its own rate (7,500 encoder rows)
inline constexpr uint32_t kMinRate = 8000, kMaxRate = 192000, kMaxChannels = 8;
// the most samples (frames x channels) one clip holds: the server's whole live budget of decoded audio, 2 GiB of fp32
// (600 s of 192 kHz audio fits it in up to 4 channels)
inline constexpr size_t kMaxSamples = (size_t(2) << 30) / sizeof(float);

enum class Format { Wav, Mp3, Flac };
std::optional<Format> format_named(std::string_view name);   // "wav", "mp3", "flac"
const char* format_name(Format format);

struct Clip {
  std::vector<float> samples;   // interleaved: frame f, channel c at f * channels + c
  uint32_t rate = 0, channels = 0;
  size_t frames() const { return channels ? samples.size() / channels : 0; }
  double seconds() const { return rate ? double(frames()) / rate : 0; }
};

// `bytes` decoded as `format` says:
// - WAV: PCM 8-bit (unsigned), 16, 24 and 32-bit integer, 32-bit float; WAVE_FORMAT_PCM, IEEE_FLOAT and EXTENSIBLE with
//   those subformats. A sample is int / 2^(bits - 1) (8-bit: (u - 128) / 128), so 16-bit PCM reads as d1's own
//   `read_audio` reads it. Chunks are walked with every size checked against the bytes left (odd sizes padded); `fmt `
//   must come before `data`; a `data` chunk that claims more than the file holds reads its whole frames there (as
//   Python's wave module and ffmpeg read a truncated file); the duration cap is checked from its size before any
//   sample is held.
// - MP3 (MPEG-1/2/2.5 layer III): dr_mp3, which trims the encoder delay and padding a LAME / Xing tag records (as
//   ffmpeg does); the caps checked as frames accrue, the decode stopped one block past them.
// - FLAC: dr_flac, its STREAMINFO length checked first when it has one; a sample is int / 2^(bits - 1) as WAV's.
// Refused (Refused): data that does not decode as the format says, no samples, a rate outside [kMinRate, kMaxRate],
// no channels or more than kMaxChannels, a float sample that is NaN or infinite, more than `max_seconds`, more than
// kMaxSamples.
Clip decode(std::span<const uint8_t> bytes, Format format, double max_seconds = kMaxClipSeconds);

// Standard base64 (RFC 4648, `=` padding optional, ASCII whitespace skipped) -> the bytes; refused at any other
// character or a stray pad. A request's clip bytes (input_audio.data) come this way.
std::vector<uint8_t> from_base64(std::string_view text);

// The same checks for samples given decoded (d1's waveform form): at least one sample, the rate and channel bounds,
// finite values, the duration and sample caps.
void check(const Clip& clip, double max_seconds = kMaxClipSeconds);

}  // namespace audio
