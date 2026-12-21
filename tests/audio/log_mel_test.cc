// log_mel_test - d1-Omni-2B's log-mel front end (src/audio/log_mel.h) against d1's own feature extractor
// (tests/audio/fixtures/mel.json, from tools/oracle/audio_fixtures.py), host only:
// - the mel filters bitwise ([201][128] fp32);
// - for clips of 1, 399, 400, 401, 559, 560 and 4,800 samples, the frame and encoder token counts, and the fp32
//   log-mel within 2e-6 of torch's (whose fp32 STFT sums in its own order), at most 1 in 1,000 bf16 features one ulp
//   off and none further.
//   log_mel_test <tests/audio/fixtures>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "audio/log_mel.h"
#include "check.h"

namespace {

uint16_t bf16(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 2);
  std::ifstream f(std::string(argv[1]) + "/mel.json");
  CHECK(f.good());
  const nlohmann::json fixture = nlohmann::json::parse(f);

  const auto& want_filters = fixture.at("filters");
  const std::vector<float>& filters = audio::mel_filters();
  CHECK_EQ(want_filters.size(), size_t(audio::kBins));
  for (uint32_t i = 0; i < audio::kBins; ++i) {
    CHECK_EQ(want_filters[i].size(), size_t(audio::kMels));
    for (uint32_t j = 0; j < audio::kMels; ++j)
      CHECK(filters[size_t(i) * audio::kMels + j] == want_filters[i][j].get<float>());
  }
  std::printf("mel filters: [201][128] bitwise\n");

  size_t features = 0, off = 0;
  for (const auto& c : fixture.at("clips")) {
    const auto samples = c.at("samples").get<std::vector<float>>();
    const size_t t = audio::frames(samples.size());
    CHECK_EQ(t, c.at("frames").get<size_t>());
    CHECK_EQ(audio::tokens(samples.size()), c.at("tokens").get<size_t>());
    const std::vector<float> mel = audio::log_mel(samples);
    const std::vector<uint16_t> feat = audio::features(samples);
    const auto& want = c.at("log_mel");
    CHECK_EQ(want.size(), t);
    double worst = 0;
    size_t clip_off = 0;
    for (size_t r = 0; r < t; ++r)
      for (uint32_t j = 0; j < audio::kMels; ++j) {
        const float w = want[r][j].get<float>();
        worst = std::max(worst, std::fabs(double(mel[r * audio::kMels + j]) - double(w)));
        const int d = ulps16(feat[r * audio::kMels + j], bf16(w));
        CHECK(d <= 1);
        clip_off += size_t(d);
      }
    std::printf("  %5zu samples: %zu frames, %zu tokens, largest fp32 difference %.3g, %zu of %zu bf16 features 1 ulp"
                " off\n", samples.size(), t, audio::tokens(samples.size()), worst, clip_off, t * audio::kMels);
    CHECK(worst <= 2e-6);   // measured 5.4e-7 at 4,800 samples
    features += t * audio::kMels;
    off += clip_off;
  }
  CHECK(off * 1000 <= features);
  std::printf("log-mel: d1's counts, %zu of %zu bf16 features 1 ulp off\nPASS\n", off, features);
  return 0;
}
