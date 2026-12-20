#pragma once
// A text prompt with two images in it, for the GPU tests that walk a request's decode and verify lists after images:
// an 8 x 8 merged grid at 16 and a one-token image at 104 (runtime::PromptMedia: each image's (t, h, w) from its start,
// the text after it at start + max(rows, cols), so the shift is -56), its rows uniform [-0.1, 0.1) bf16.
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "check.h"
#include "runtime/prompt_media.h"

namespace media_prompt {

constexpr uint32_t kPad = 248056;   // <|image_pad|>: the Qwen family's
constexpr uint32_t kAt = 16, kGrid = 8, kOneAt = kAt + kGrid * kGrid + 24;

struct Prompt {
  std::vector<uint32_t> ids;
  std::shared_ptr<const runtime::PromptMedia> media;
};

// `n` image rows of `hidden` bf16 words, uniform [-0.1, 0.1) from `seed`
inline std::vector<uint16_t> random_rows(uint32_t n, uint32_t hidden, uint32_t seed) {
  std::vector<uint16_t> v;
  for (uint32_t i = 0; i < n * hidden; ++i) {
    seed = seed * 1664525u + 1013904223u;
    const float f = (float(seed >> 8) / float(1u << 24) - 0.5f) * 0.2f;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    v.push_back(uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16));
  }
  return v;
}

// `text`'s first 16 ids, the grid's pads, ids 16..39, the one-token image's pad, the rest
inline Prompt two_images(const std::vector<uint32_t>& text, uint32_t hidden) {
  CHECK(text.size() >= 40);
  Prompt p;
  p.ids.assign(text.begin(), text.begin() + kAt);
  p.ids.insert(p.ids.end(), kGrid * kGrid, kPad);
  p.ids.insert(p.ids.end(), text.begin() + kAt, text.begin() + 40);
  p.ids.push_back(kPad);
  p.ids.insert(p.ids.end(), text.begin() + 40, text.end());
  auto m = std::make_shared<runtime::PromptMedia>();
  int32_t shift = 0;
  for (uint32_t t = 0; t <= kOneAt; ++t) {
    if (t >= kAt && t < kAt + kGrid * kGrid) {
      const uint32_t i = t - kAt;
      m->pos.push_back({kAt, kAt + i / kGrid, kAt + i % kGrid});
      if (i + 1 == kGrid * kGrid) shift = int32_t(kAt + kGrid) - int32_t(t + 1);
    } else {
      const uint32_t q = uint32_t(int32_t(t) + shift);   // text, and the one-token image: all three axes at q
      m->pos.push_back({q, q, q});
    }
  }
  m->shift = shift;
  m->rows.push_back({kAt, std::make_shared<const std::vector<uint16_t>>(random_rows(kGrid * kGrid, hidden, 12345))});
  m->rows.push_back({kOneAt, std::make_shared<const std::vector<uint16_t>>(random_rows(1, hidden, 54321))});
  p.media = m;
  return p;
}

}  // namespace media_prompt
