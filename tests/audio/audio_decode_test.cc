// audio_decode_test - src/audio's clip decoding and d1's resampler, host only:
// - WAV: every accepted sample format (PCM 8 / 16 / 24 / 32-bit, 32-bit float, WAVE_FORMAT_EXTENSIBLE with either)
//   at 1 to 8 channels read to the values int / 2^(bits - 1) gives; a truncated data chunk read to its whole frames;
//   the duration cap from the header (one frame past it refused, before any sample is held);
// - the resampler (audio::to_16k) against d1's own `media.resampled` (tests/audio/fixtures/resample.json, from
//   tools/oracle/audio_fixtures.py): 44.1, 48, 22.05 and 8 kHz within 1e-6, the channel mean of 2, 3 and 5 channels
//   at 16 kHz bitwise (its order: d1 averages in numpy float32), and the fixture's WAV clips decoded and resampled as
//   d1 reads them;
// - MP3 and FLAC (tests/audio/fixtures/codecs.json, encoded by ffmpeg from seeded tones): each MP3's frame count is
//   the one ffmpeg decodes (dr_mp3 trims the LAME / Xing delay and padding as ffmpeg does; the clip without a tag is
//   read whole as ffmpeg reads it) and one MP3's samples are within 1e-3 of ffmpeg's; each FLAC's samples equal its
//   source WAV's (16 and 24-bit) bit for bit;
// - with a second folder (d1-Omni-2B's golden audio clips, tools/oracle/d1_golden.py speech): each clip X with ffmpeg's
//   decode beside it (X.ffmpeg.f32) decoded here to ffmpeg's sample count, 24-bit and float WAV bit for bit, MP3
//   within 1e-3 (the largest difference printed), and a clip whose ffmpeg decode passes 600 s refused (the copies are
//   mono at 16 kHz); said once and passed over while the folder is missing.
//
//   audio_decode_test <tests/audio/fixtures> [<golden audio clips>]
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "audio/decode.h"
#include "audio/resample.h"
#include "check.h"

namespace {

using bytes = std::vector<uint8_t>;

void put16(bytes& b, uint32_t v) { b.push_back(uint8_t(v)), b.push_back(uint8_t(v >> 8)); }
void put32(bytes& b, uint32_t v) { put16(b, v & 0xFFFF), put16(b, v >> 16); }
void tag(bytes& b, const char* t) { b.insert(b.end(), t, t + 4); }

// A RIFF WAV of `payload` (the data chunk's bytes): format `fmt_tag` (1 PCM, 3 float) or, `extensible`, 0xFFFE with
// that subformat
bytes wav(uint16_t fmt_tag, uint16_t bits, uint16_t channels, uint32_t rate, const bytes& payload,
          bool extensible = false) {
  bytes fmt;
  put16(fmt, extensible ? 0xFFFE : fmt_tag);
  put16(fmt, channels);
  put32(fmt, rate);
  put32(fmt, rate * channels * (bits / 8u));
  put16(fmt, uint16_t(channels * (bits / 8u)));
  put16(fmt, bits);
  if (extensible) {
    put16(fmt, 22);
    put16(fmt, bits);
    put32(fmt, 0);
    put16(fmt, fmt_tag);
    const uint8_t tail[14] = {0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};
    fmt.insert(fmt.end(), tail, tail + 14);
  }
  bytes out;
  tag(out, "RIFF");
  put32(out, uint32_t(4 + 8 + fmt.size() + 8 + payload.size()));
  tag(out, "WAVE");
  tag(out, "fmt ");
  put32(out, uint32_t(fmt.size()));
  out.insert(out.end(), fmt.begin(), fmt.end());
  tag(out, "data");
  put32(out, uint32_t(payload.size()));
  out.insert(out.end(), payload.begin(), payload.end());
  return out;
}

audio::Clip decode(const bytes& b, double max_seconds = audio::kMaxClipSeconds) {
  return audio::decode(b, audio::Format::Wav, max_seconds);
}

void refused(const bytes& b, const char* phrase, double max_seconds = audio::kMaxClipSeconds) {
  try {
    (void)decode(b, max_seconds);
  } catch (const audio::Refused& e) {
    if (std::string(e.what()).find(phrase) == std::string::npos) {
      std::fprintf(stderr, "refused, but '%s' does not hold '%s'\n", e.what(), phrase);
      std::exit(1);
    }
    std::printf("  refused: %s\n", e.what());
    return;
  }
  std::fprintf(stderr, "not refused (expected '%s')\n", phrase);
  std::exit(1);
}

// Every accepted format at 1, 2, 6 and 8 channels: frames of sample values that walk each format's range, read back to
// int / 2^(bits - 1)
void formats() {
  for (uint16_t channels : {1, 2, 6, 8}) {
    const uint32_t frames = 257;
    for (int kind = 0; kind < 7; ++kind) {
      const uint16_t bits = std::array<uint16_t, 7>{8, 16, 24, 32, 32, 16, 32}[size_t(kind)];
      const bool fl = kind == 4 || kind == 6, ext = kind >= 5;
      bytes payload;
      std::vector<float> want;
      for (uint32_t i = 0; i < frames * channels; ++i) {
        const double x = std::sin(0.37 * i + channels) * 0.999;
        if (fl) {
          const float v = float(x * 1.5);   // float WAV is not clipped to [-1, 1]
          uint32_t u;
          std::memcpy(&u, &v, 4);
          put32(payload, u);
          want.push_back(v);
        } else if (bits == 8) {
          const int v = int(std::lround(x * 127)) + 128;
          payload.push_back(uint8_t(v));
          want.push_back(float(v - 128) / 128.0f);
        } else if (bits == 16) {
          const int v = int(std::lround(x * 32767));
          put16(payload, uint32_t(v));
          want.push_back(float(v) / 32768.0f);
        } else if (bits == 24) {
          const int32_t v = int32_t(std::lround(x * 8388607));
          payload.push_back(uint8_t(v)), payload.push_back(uint8_t(v >> 8)), payload.push_back(uint8_t(v >> 16));
          want.push_back(float(v) / 8388608.0f);
        } else {
          const int32_t v = int32_t(std::llround(x * 2147483647.0));
          put32(payload, uint32_t(v));
          want.push_back(float(v) / 2147483648.0f);
        }
      }
      const audio::Clip c = decode(wav(fl ? 3 : 1, bits, channels, 22050, payload, ext));
      CHECK_EQ(c.channels, uint32_t(channels));
      CHECK_EQ(c.rate, 22050u);
      CHECK_EQ(c.frames(), size_t(frames));
      CHECK(c.samples == want);
    }
  }
  // the extremes of 16-bit PCM: -32768 reads -1 exactly, 32767 just under 1
  bytes p;
  put16(p, 0x8000), put16(p, 0x7FFF), put16(p, 0);
  const audio::Clip c = decode(wav(1, 16, 1, 16000, p));
  CHECK(c.samples == (std::vector<float>{-1.0f, 32767.0f / 32768.0f, 0.0f}));
  std::printf("WAV: PCM 8 / 16 / 24 / 32-bit, float, extensible at 1, 2, 6, 8 channels read exactly\n");
}

void structure() {
  bytes p(4 * 100, 0);
  // a data chunk that claims more than the file holds: its whole frames there
  bytes b = wav(1, 16, 2, 16000, p);
  b.resize(b.size() - 3);   // 99 whole frames and 1 byte
  CHECK_EQ(decode(b).frames(), size_t(99));
  // a chunk before fmt, odd-sized and padded
  bytes odd;
  tag(odd, "RIFF");
  put32(odd, 0);
  tag(odd, "WAVE");
  tag(odd, "LIST");
  put32(odd, 3);
  odd.insert(odd.end(), {'a', 'b', 'c', 0});
  const bytes rest = wav(1, 16, 1, 16000, bytes(20, 0));
  odd.insert(odd.end(), rest.begin() + 12, rest.end());
  CHECK_EQ(decode(odd).frames(), size_t(10));
  refused(bytes{'R', 'I', 'F', 'F'}, "no RIFF / WAVE header");
  refused(wav(1, 16, 9, 16000, bytes(18, 0)), "9 channels");
  refused(wav(1, 16, 1, 7999, bytes(2, 0)), "7999 Hz");
  refused(wav(1, 16, 1, 192001, bytes(2, 0)), "192001 Hz");
  refused(wav(1, 12, 1, 16000, bytes(2, 0)), "12-bit");
  refused(wav(3, 64, 1, 16000, bytes(8, 0)), "64-bit");
  refused(wav(1, 16, 1, 16000, bytes()), "no samples");
  bytes nan;
  put32(nan, 0x7FC00000);
  refused(wav(3, 32, 1, 16000, nan), "NaN");
  std::printf("WAV: truncated data, odd chunks, the refusals\n");
}

// one frame past the cap is refused before any sample is held: 1 s at 8 kHz (a small cap), and the 600 s default
void cap() {
  CHECK_EQ(decode(wav(1, 8, 1, 8000, bytes(8000, 128)), 1.0).frames(), size_t(8000));
  refused(wav(1, 8, 1, 8000, bytes(8001, 128)), "one clip is at most 1.0 s", 1.0);
  const size_t frames = size_t(audio::kMaxClipSeconds) * 8000;
  CHECK_EQ(decode(wav(1, 8, 1, 8000, bytes(frames, 128))).frames(), frames);
  refused(wav(1, 8, 1, 8000, bytes(frames + 1, 128)), "one clip is at most 600.0 s");
  std::printf("cap: 600 s exactly read, one frame past refused\n");
}

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  CHECK(f.good());
  return {std::istreambuf_iterator<char>(f), {}};
}

void resampler(const std::string& dir) {
  std::ifstream f(dir + "/resample.json");
  CHECK(f.good());
  const nlohmann::json fixture = nlohmann::json::parse(f);
  for (const auto& c : fixture.at("cases")) {
    audio::Clip clip;
    if (c.contains("wav")) {
      clip = audio::decode(read_file(dir + "/" + c["wav"].get<std::string>()), audio::Format::Wav);
    } else {
      const auto& in = c.at("input");
      clip.rate = c.at("rate").get<uint32_t>();
      clip.channels = uint32_t(in.size());
      const size_t n = in[0].size();
      clip.samples.resize(n * clip.channels);
      for (size_t ch = 0; ch < clip.channels; ++ch)
        for (size_t i = 0; i < n; ++i) clip.samples[i * clip.channels + ch] = in[ch][i].get<float>();
    }
    const auto want = c.at("output").get<std::vector<float>>();
    CHECK_EQ(audio::resampled_length(clip.frames(), clip.rate), want.size());
    const std::vector<float> got = audio::to_16k(clip);
    CHECK_EQ(got.size(), want.size());
    double worst = 0;
    for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::fabs(double(got[i]) - double(want[i])));
    const bool mean_only = clip.rate == audio::kTargetRate;
    std::printf("  %-16s %u Hz x %u: %zu -> %zu samples, largest difference %.3g%s\n", c["name"].get<std::string>().c_str(),
                clip.rate, clip.channels, clip.frames(), got.size(), worst, mean_only ? " (the channel mean: bitwise)" : "");
    CHECK(mean_only ? got == want : worst <= 1e-6);
  }
  std::printf("resampler: d1's resampled at every rate, the channel mean bitwise\n");
}

void codecs(const std::string& dir) {
  std::ifstream f(dir + "/codecs.json");
  CHECK(f.good());
  const nlohmann::json index = nlohmann::json::parse(f);
  for (const auto& [name, c] : index.items()) {
    const audio::Format format = name.ends_with(".mp3") ? audio::Format::Mp3 : audio::Format::Flac;
    const audio::Clip clip = audio::decode(read_file(dir + "/" + name), format);
    std::printf("  %-22s %u Hz x %u: %zu frames (ffmpeg %zu)", name.c_str(), clip.rate, clip.channels, clip.frames(),
                c.at("frames").get<size_t>());
    CHECK_EQ(clip.rate, c.at("rate").get<uint32_t>());
    CHECK_EQ(clip.channels, c.at("channels").get<uint32_t>());
    CHECK_EQ(clip.frames(), c.at("frames").get<size_t>());
    if (c.contains("source")) {
      CHECK(clip.samples == audio::decode(read_file(dir + "/" + c["source"].get<std::string>()), audio::Format::Wav).samples);
      std::printf(", the source WAV's samples bit for bit");
    }
    if (c.contains("ffmpeg")) {
      const std::vector<uint8_t> raw = read_file(dir + "/" + c["ffmpeg"].get<std::string>());
      CHECK_EQ(raw.size(), clip.samples.size() * 4);
      double worst = 0;
      for (size_t i = 0; i < clip.samples.size(); ++i) {
        float v;
        std::memcpy(&v, &raw[i * 4], 4);
        worst = std::max(worst, std::fabs(double(v) - double(clip.samples[i])));
      }
      std::printf(", largest difference to ffmpeg's samples %.3g", worst);
      CHECK(worst <= 1e-3);
    }
    std::printf("\n");
  }
  std::printf("MP3 and FLAC: ffmpeg's frame counts, FLAC exact\n");
}

void golden(const std::string& dir) {
  namespace fs = std::filesystem;
  if (!fs::is_directory(dir)) {
    std::printf("golden clips: %s missing, passed over\n", dir.c_str());
    return;
  }
  std::vector<std::string> names;
  for (const fs::directory_entry& f : fs::directory_iterator(dir))
    if (f.path().string().ends_with(".ffmpeg.f32")) names.push_back(f.path().filename().string());
  std::sort(names.begin(), names.end());
  for (const std::string& raw_name : names) {
    const std::string name = raw_name.substr(0, raw_name.size() - std::strlen(".ffmpeg.f32"));
    const bool mp3 = name.ends_with(".mp3");
    const std::vector<uint8_t> raw = read_file(dir + "/" + raw_name);
    std::vector<float> want(raw.size() / 4);
    std::memcpy(want.data(), raw.data(), want.size() * 4);
    audio::Clip clip;
    try {
      clip = audio::decode(read_file(dir + "/" + name), mp3 ? audio::Format::Mp3 : audio::Format::Wav);
    } catch (const audio::Refused& e) {
      std::printf("  %-26s refused, ffmpeg's decode %.3f s: %s\n", name.c_str(), double(want.size()) / audio::kTargetRate,
                  e.what());
      CHECK(double(want.size()) > audio::kMaxClipSeconds * audio::kTargetRate);
      continue;
    }
    std::printf("  %-26s %u Hz x %u: %zu frames (ffmpeg %zu)", name.c_str(), clip.rate, clip.channels, clip.frames(),
                want.size() / clip.channels);
    CHECK_EQ(clip.samples.size(), want.size());
    double worst = 0;
    for (size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::fabs(double(want[i]) - double(clip.samples[i])));
    std::printf(", largest difference %.3g\n", worst);
    CHECK(mp3 ? worst <= 1e-3 : clip.samples == want);
  }
  CHECK(!names.empty());
  std::printf("golden clips: %zu at ffmpeg's sample counts (past 600 s refused), WAV bit for bit, MP3 within 1e-3\n", names.size());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) {
    std::fprintf(stderr, "usage: audio_decode_test <tests/audio/fixtures> [<golden audio clips>]\n");
    return 2;
  }
  formats();
  structure();
  cap();
  resampler(argv[1]);
  codecs(argv[1]);
  if (argc == 3) golden(argv[2]);
  std::printf("PASS\n");
  return 0;
}
