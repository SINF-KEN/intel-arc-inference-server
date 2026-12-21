#include "audio/decode.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "dr_libs/dr_flac.h"
#include "dr_libs/dr_mp3.h"

namespace audio {
namespace {

[[noreturn]] void refuse(const std::string& why) { throw Refused(why); }

uint16_t u16(const uint8_t* p) { return uint16_t(p[0] | p[1] << 8); }
uint32_t u32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }

std::string chunk_name(const uint8_t* p) {   // a chunk id as text, a byte outside printable ASCII as \xNN
  std::string out;
  for (int i = 0; i < 4; ++i) {
    if (p[i] >= 0x20 && p[i] < 0x7F) {
      out += char(p[i]);
    } else {
      char b[8];
      std::snprintf(b, sizeof b, "\\x%02x", p[i]);
      out += b;
    }
  }
  return out;
}

std::string seconds_text(double s) {
  char b[32];
  std::snprintf(b, sizeof b, "%.1f", s);
  return b;
}

void check_stream(uint32_t rate, uint32_t channels) {
  if (channels == 0 || channels > kMaxChannels)
    refuse(std::to_string(channels) + " channels: a clip has 1 to " + std::to_string(kMaxChannels));
  if (rate < kMinRate || rate > kMaxRate)
    refuse("a sampling rate of " + std::to_string(rate) + " Hz: this server reads " + std::to_string(kMinRate) +
           " to " + std::to_string(kMaxRate) + " Hz");
}

// the duration and sample caps for `frames` frames, before they are held
void check_length(uint64_t frames, uint32_t rate, uint32_t channels, double max_seconds) {
  if (frames == 0) refuse("the clip holds no samples");
  if (double(frames) > max_seconds * double(rate))
    refuse("a clip of " + std::to_string(frames) + " frames at " + std::to_string(rate) + " Hz (" +
           seconds_text(double(frames) / rate) + " s): one clip is at most " + seconds_text(max_seconds) + " s");
  if (frames * channels > kMaxSamples)
    refuse("a clip of " + std::to_string(frames) + " frames x " + std::to_string(channels) +
           " channels: past the decoded audio one clip may hold (" + std::to_string(kMaxSamples) + " samples)");
}

// KSDATAFORMAT_SUBTYPE_PCM / _IEEE_FLOAT past their first two bytes
constexpr uint8_t kSubformatTail[14] = {0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};

Clip decode_wav(std::span<const uint8_t> b, double max_seconds) {
  if (b.size() < 12 || std::memcmp(b.data(), "RIFF", 4) != 0 || std::memcmp(b.data() + 8, "WAVE", 4) != 0) {
    if (b.size() >= 4 && std::memcmp(b.data(), "RF64", 4) == 0) refuse("an RF64 WAV file: this server reads RIFF WAV");
    refuse("not a WAV file (no RIFF / WAVE header)");
  }
  bool fmt = false;
  uint16_t tag = 0, bits = 0, block = 0;
  uint32_t rate = 0, channels = 0;
  size_t at = 12;
  while (b.size() - at >= 8) {
    const uint8_t* head = b.data() + at;
    const uint32_t len = u32(head + 4);
    at += 8;
    const size_t left = b.size() - at;
    if (std::memcmp(head, "data", 4) == 0) {
      if (!fmt) refuse("the WAV data chunk comes before its fmt chunk");
      const uint64_t frames = std::min<uint64_t>(len, left) / block;
      check_length(frames, rate, channels, max_seconds);
      Clip clip;
      clip.rate = rate;
      clip.channels = channels;
      clip.samples.resize(size_t(frames) * channels);
      const uint8_t* p = b.data() + at;
      float* out = clip.samples.data();
      const size_t n = clip.samples.size();
      if (tag == 3) {
        for (size_t i = 0; i < n; ++i, p += 4) {
          std::memcpy(&out[i], p, 4);
          if (!std::isfinite(out[i])) refuse("a float WAV sample is NaN or infinite");
        }
      } else if (bits == 8) {
        for (size_t i = 0; i < n; ++i) out[i] = float(int(p[i]) - 128) / 128.0f;
      } else if (bits == 16) {
        for (size_t i = 0; i < n; ++i, p += 2) out[i] = float(int16_t(u16(p))) / 32768.0f;
      } else if (bits == 24) {
        for (size_t i = 0; i < n; ++i, p += 3) {
          const int32_t v = int32_t(uint32_t(p[0]) << 8 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 24) >> 8;
          out[i] = float(v) / 8388608.0f;
        }
      } else {
        for (size_t i = 0; i < n; ++i, p += 4) out[i] = float(int32_t(u32(p))) / 2147483648.0f;
      }
      return clip;
    }
    if (len > left)
      refuse("the WAV chunk '" + chunk_name(head) + "' claims " + std::to_string(len) + " bytes, " +
             std::to_string(left) + " are left");
    if (std::memcmp(head, "fmt ", 4) == 0) {
      if (fmt) refuse("a WAV file with two fmt chunks");
      if (len < 16) refuse("a WAV fmt chunk of " + std::to_string(len) + " bytes (16 at least)");
      const uint8_t* f = b.data() + at;
      tag = u16(f);
      channels = u16(f + 2);
      rate = u32(f + 4);
      block = u16(f + 12);
      bits = u16(f + 14);
      if (tag == 0xFFFE) {   // WAVE_FORMAT_EXTENSIBLE: the subformat GUID names the sample type
        if (len < 40 || u16(f + 16) < 22) refuse("a WAVE_FORMAT_EXTENSIBLE fmt chunk without its subformat");
        if (std::memcmp(f + 26, kSubformatTail, sizeof kSubformatTail) != 0)
          refuse("a WAVE_FORMAT_EXTENSIBLE subformat that is neither PCM nor IEEE float");
        tag = u16(f + 24);
      }
      const bool pcm = tag == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32);
      if (!pcm && !(tag == 3 && bits == 32))
        refuse("WAV format " + std::to_string(tag) + " with " + std::to_string(bits) +
               "-bit samples: this server reads PCM 8, 16, 24 and 32-bit and 32-bit float");
      check_stream(rate, channels);
      if (uint32_t(block) != channels * (bits / 8u))
        refuse("a WAV block align of " + std::to_string(block) + " bytes for " + std::to_string(channels) + " x " +
               std::to_string(bits) + "-bit samples");
      fmt = true;
    }
    at += len;
    if (len & 1) at = std::min(at + 1, b.size());   // a chunk of odd size is padded to an even one
  }
  refuse(fmt ? "a WAV file without a data chunk" : "a WAV file without fmt and data chunks");
}

// Frames read `block` at a time by `read` (frames asked, into) until it gives none, the caps checked before each block
// is kept: a stream with no end is refused one block past the cap.
template <class Read>
void read_blocks(Clip& clip, double max_seconds, Read read) {
  constexpr size_t block = 4096;
  std::vector<float> buf(block * clip.channels);
  for (;;) {
    const size_t got = read(block, buf.data());
    if (got == 0) break;
    check_length(clip.frames() + got, clip.rate, clip.channels, max_seconds);
    clip.samples.insert(clip.samples.end(), buf.begin(), buf.begin() + long(got * clip.channels));
  }
  check_length(clip.frames(), clip.rate, clip.channels, max_seconds);
}

Clip decode_mp3(std::span<const uint8_t> b, double max_seconds) {
  drmp3 mp3;
  if (b.empty() || !drmp3_init_memory(&mp3, b.data(), b.size(), nullptr))
    refuse("data that does not decode as MP3 (no MPEG audio frame)");
  const std::unique_ptr<drmp3, void (*)(drmp3*)> done(&mp3, drmp3_uninit);
  Clip clip;
  clip.rate = mp3.sampleRate;
  clip.channels = mp3.channels;
  check_stream(clip.rate, clip.channels);
  read_blocks(clip, max_seconds,
              [&](size_t frames, float* into) { return size_t(drmp3_read_pcm_frames_f32(&mp3, frames, into)); });
  return clip;
}

Clip decode_flac(std::span<const uint8_t> b, double max_seconds) {
  drflac* flac = b.empty() ? nullptr : drflac_open_memory(b.data(), b.size(), nullptr);
  if (flac == nullptr) refuse("data that does not decode as FLAC (no fLaC stream header)");
  const std::unique_ptr<drflac, void (*)(drflac*)> done(flac, drflac_close);
  Clip clip;
  clip.rate = flac->sampleRate;
  clip.channels = flac->channels;
  check_stream(clip.rate, clip.channels);
  if (flac->totalPCMFrameCount != 0) check_length(flac->totalPCMFrameCount, clip.rate, clip.channels, max_seconds);
  std::vector<int32_t> ints;
  read_blocks(clip, max_seconds, [&](size_t frames, float* into) {
    ints.resize(frames * clip.channels);
    const size_t got = size_t(drflac_read_pcm_frames_s32(flac, frames, ints.data()));
    for (size_t i = 0; i < got * clip.channels; ++i) into[i] = float(ints[i]) * 0x1p-31f;   // the sample left-aligned
    return got;
  });
  return clip;
}

}  // namespace

std::optional<Format> format_named(std::string_view name) {
  if (name == "wav") return Format::Wav;
  if (name == "mp3") return Format::Mp3;
  if (name == "flac") return Format::Flac;
  return std::nullopt;
}

const char* format_name(Format format) {
  switch (format) {
    case Format::Wav: return "wav";
    case Format::Mp3: return "mp3";
    case Format::Flac: return "flac";
  }
  return "?";
}

Clip decode(std::span<const uint8_t> bytes, Format format, double max_seconds) {
  switch (format) {
    case Format::Wav: return decode_wav(bytes, max_seconds);
    case Format::Mp3: return decode_mp3(bytes, max_seconds);
    case Format::Flac: return decode_flac(bytes, max_seconds);
  }
  refuse("an unknown audio format");
}

std::vector<uint8_t> from_base64(std::string_view text) {
  std::vector<uint8_t> out;
  out.reserve(text.size() / 4 * 3);
  uint32_t acc = 0;
  int bits = 0;
  bool padded = false;
  for (const char c : text) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
    int v = -1;
    if (c >= 'A' && c <= 'Z') v = c - 'A';
    else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
    else if (c >= '0' && c <= '9') v = c - '0' + 52;
    else if (c == '+') v = 62;
    else if (c == '/') v = 63;
    if (c == '=') {
      padded = true;
      continue;
    }
    if (v < 0 || padded) refuse("the clip's base64 holds a character outside its alphabet or past its padding");
    acc = acc << 6 | uint32_t(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(uint8_t(acc >> bits));
    }
  }
  if (bits >= 6) refuse("the clip's base64 ends inside a byte");
  return out;
}

void check(const Clip& clip, double max_seconds) {
  check_stream(clip.rate, clip.channels);
  if (clip.samples.size() % clip.channels) refuse("a waveform whose channels hold different sample counts");
  check_length(clip.frames(), clip.rate, clip.channels, max_seconds);
  for (float v : clip.samples)
    if (!std::isfinite(v)) refuse("a waveform sample is NaN or infinite");
}

}  // namespace audio
