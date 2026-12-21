// Hostile audio bytes, built here from the clips of tests/audio/fixtures: each one decodes or is refused with
// audio::Refused (the request's 400), none crashes or reads past its bytes. Host only.
// - every format: empty input, zeros, seeded noise, each fixture truncated at many places and with bytes flipped;
// - an MP3 with no length anywhere (three untagged clips back to back, 1.5 s) under a 1 s cap: refused as it decodes;
// - a FLAC whose STREAMINFO claims 2^36 - 1 frames: refused from the header, before a frame is read; the same FLAC
//   with its length unknown (0) under a cap shorter than it: refused as it decodes;
// - a WAV whose data chunk claims 4 GiB: its whole frames there.
//   hostile_audio_test <tests/audio/fixtures>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "audio/decode.h"
#include "check.h"

namespace {

using bytes = std::vector<uint8_t>;
std::string g_dir;
int g_decoded = 0, g_refused = 0;

bytes read_file(const std::string& name) {
  std::ifstream f(g_dir + "/" + name, std::ios::binary);
  CHECK(f.good());
  return {std::istreambuf_iterator<char>(f), {}};
}

// "" when b decodes, else the refusal; anything but audio::Refused escapes and fails the test
std::string outcome(const bytes& b, audio::Format format, double max_seconds = audio::kMaxClipSeconds) {
  try {
    const audio::Clip c = audio::decode(b, format, max_seconds);
    CHECK(c.frames() > 0 && c.samples.size() == c.frames() * c.channels);
    ++g_decoded;
    return "";
  } catch (const audio::Refused& e) {
    ++g_refused;
    return e.what();
  }
}

void refused(const bytes& b, audio::Format format, const char* phrase, double max_seconds = audio::kMaxClipSeconds) {
  const std::string why = outcome(b, format, max_seconds);
  std::printf("  %s: %s\n", audio::format_name(format), why.empty() ? "(decoded)" : why.c_str());
  CHECK(why.find(phrase) != std::string::npos);
}

void mangled(const std::string& name, audio::Format format) {
  const bytes whole = read_file(name);
  for (size_t cut = 0; cut < whole.size(); cut += 1 + whole.size() / 97)
    (void)outcome(bytes(whole.begin(), whole.begin() + long(cut)), format);
  std::mt19937 rng(7);
  for (int i = 0; i < 200; ++i) {
    bytes b = whole;
    for (int k = 0; k < 8; ++k) b[rng() % b.size()] ^= uint8_t(1u << (rng() % 8));
    (void)outcome(b, format);
  }
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 2);
  g_dir = argv[1];
  using audio::Format;
  for (Format f : {Format::Wav, Format::Mp3, Format::Flac}) {
    CHECK(outcome({}, f) != "");
    CHECK(outcome(bytes(4096, 0), f) != "");
    std::mt19937 rng(uint32_t(f) + 1);
    bytes noise(65536);
    for (uint8_t& v : noise) v = uint8_t(rng());
    (void)outcome(noise, f);
  }
  for (const char* name : {"tone_44k_stereo.mp3", "tone_16k_vbr.mp3", "tone_8k.mp3", "tone_44k_no_tag.mp3"})
    mangled(name, Format::Mp3);
  for (const char* name : {"tone_16k.flac", "tone_48k_24bit.flac"}) mangled(name, Format::Flac);
  for (const char* name : {"tone_16k.wav", "tone_48k_24bit.wav", "stereo_44k.wav"}) mangled(name, Format::Wav);
  // a WAV given as MP3 or FLAC, an MP3 given as WAV: refused or decoded, never more
  (void)outcome(read_file("tone_16k.wav"), Format::Mp3);
  (void)outcome(read_file("tone_16k.wav"), Format::Flac);
  refused(read_file("tone_8k.mp3"), Format::Wav, "no RIFF / WAVE header");

  // an MP3 with no length: three untagged 0.5 s clips back to back, read past a 1 s cap
  const bytes one = read_file("tone_44k_no_tag.mp3");
  bytes three;
  for (int i = 0; i < 3; ++i) three.insert(three.end(), one.begin(), one.end());
  CHECK(outcome(three, Format::Mp3, 2.0).empty());
  refused(three, Format::Mp3, "one clip is at most 1.0 s", 1.0);

  // FLAC STREAMINFO (its data from byte 8): the total sample count is the low 4 bits of byte 21 and bytes 22..25
  bytes flac = read_file("tone_16k.flac");
  CHECK(flac.size() > 26 && (flac[4] & 0x7F) == 0);
  bytes lying = flac;
  lying[21] |= 0x0F;
  for (int i = 22; i < 26; ++i) lying[size_t(i)] = 0xFF;
  refused(lying, Format::Flac, "one clip is at most 600.0 s");
  bytes unknown = flac;
  unknown[21] &= 0xF0;
  for (int i = 22; i < 26; ++i) unknown[size_t(i)] = 0;
  CHECK(outcome(unknown, Format::Flac).empty());
  refused(unknown, Format::Flac, "one clip is at most 0.1 s", 0.1);

  // a WAV data chunk that claims 0xFFFFFFFF bytes: the whole frames the file holds
  bytes wav = read_file("tone_16k.wav");
  size_t data = 12;
  while (std::string(wav.begin() + long(data), wav.begin() + long(data) + 4) != "data")
    data += 8 + (wav[data + 4] | wav[data + 5] << 8 | wav[data + 6] << 16 | size_t(wav[data + 7]) << 24);
  const size_t frames = (wav.size() - data - 8) / 2;
  for (int i = 4; i < 8; ++i) wav[data + size_t(i)] = 0xFF;
  CHECK_EQ(audio::decode(wav, Format::Wav).frames(), frames);

  std::printf("%d decoded, %d refused, none crashed\nPASS\n", g_decoded, g_refused);
  return 0;
}
