// runtime/qwen4exp/qwen4exp_media.h on the host, against expected values written out by hand: a prompt of 3 text
// tokens, a 2 x 3 image (6 pad tokens at 3..8, rows at h 3..4 and w 3..5) and 4 text tokens after it at 6.. (shift -3):
//   1. media_position: the table's (t, h, w) inside the prompt, t + shift on every axis past it, t without media
//   2. fill_chunk_media at every chunk start and width, the starts that are not multiples of 4 included: the lead rows
//      (pos % 4 tokens before the chunk, the indexer's group start) and the chunk's own, each token's (t, h, w) in that
//      order; the rows copied to row0 + their chunk row and the runs naming them
//   3. media_decodable: false wherever a token in [from, to) or the group before `from` is not at t + shift or has rows
//   4. check_media's refusals
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "runtime/qwen4exp/qwen4exp_media.h"

namespace {
namespace rq = runtime::qwen4exp;
using P3 = std::array<uint32_t, 3>;
constexpr uint32_t kHidden = 2;

// the prompt above: 3 text, 6 image (h 3..4 x w 3..5, t 3), 4 text from 6
runtime::PromptMedia media() {
  runtime::PromptMedia m;
  for (uint32_t t = 0; t < 3; ++t) m.pos.push_back({t, t, t});
  for (uint32_t r = 0; r < 2; ++r)
    for (uint32_t c = 0; c < 3; ++c) m.pos.push_back({3, 3 + r, 3 + c});
  for (uint32_t t = 0; t < 4; ++t) m.pos.push_back({6 + t, 6 + t, 6 + t});
  m.shift = -3;   // the last prompt token, 12, is at 9
  auto rows = std::make_shared<std::vector<uint16_t>>();
  for (uint16_t v = 0; v < 6 * kHidden; ++v) rows->push_back(uint16_t(100 + v));
  m.rows.push_back({3, std::move(rows)});
  return m;
}

// token t's positions as written out above
P3 expected(uint32_t t) {
  if (t < 3) return {t, t, t};
  if (t < 9) return {3, 3 + (t - 3) / 3, 3 + (t - 3) % 3};
  return {t - 3, t - 3, t - 3};
}

void expect_refusal(const runtime::PromptMedia& m, const char* mentions) {
  try {
    rq::check_media(m, kHidden);
  } catch (const std::invalid_argument& e) {
    if (std::string(e.what()).find(mentions) != std::string::npos) return;
    std::fprintf(stderr, "refusal \"%s\" does not mention \"%s\"\n", e.what(), mentions);
    std::exit(1);
  }
  std::fprintf(stderr, "no refusal mentioning \"%s\"\n", mentions);
  std::exit(1);
}

}  // namespace

int main() {
  const runtime::PromptMedia m = media();
  rq::check_media(m, kHidden);
  // 1. the table, then past it
  for (uint32_t t = 0; t < 20; ++t) {
    CHECK(rq::media_position(&m, t) == expected(t));
    CHECK(rq::media_position(nullptr, t) == (P3{t, t, t}));
  }
  CHECK(rq::media_position(&m, 4) == (P3{3, 3, 4}));   // h then w: row 0, column 1
  CHECK(rq::media_position(&m, 6) == (P3{3, 4, 3}));   // row 1, column 0

  // 2. every chunk of the prompt and a little past it
  uint32_t checked = 0;
  for (uint32_t pos = 0; pos < 14; ++pos)
    for (uint32_t C = 1; pos + C <= 16; ++C) {
      const uint32_t lead = pos % rq::kMediaBlock, row0 = 1;
      std::vector<uint32_t> pos3((lead + C) * 3, 0xffffffffu);
      std::vector<uint16_t> stage((row0 + C) * kHidden, 0);
      rq::MediaRuns runs{{99, 99}};
      rq::fill_chunk_media(&m, pos, C, kHidden, pos3.data(), stage.data(), row0, runs);
      for (uint32_t i = 0; i < lead + C; ++i)
        CHECK((P3{pos3[i * 3], pos3[i * 3 + 1], pos3[i * 3 + 2]}) == expected(pos - lead + i));
      const uint32_t a = std::max(3u, pos), b = std::min(9u, pos + C);
      if (a < b) {
        CHECK_EQ(runs.size(), size_t(1));
        CHECK(runs[0] == (std::array<uint32_t, 2>{a - pos, b - a}));
      } else {
        CHECK(runs.empty());
      }
      for (uint32_t r = 0; r < C; ++r)
        for (uint32_t k = 0; k < kHidden; ++k) {
          const uint32_t t = pos + r;
          const uint16_t want = t >= 3 && t < 9 ? uint16_t(100 + (t - 3) * kHidden + k) : 0;
          CHECK_EQ(stage[(row0 + r) * kHidden + k], want);
        }
      CHECK_EQ(stage[0], 0);   // nothing before row0
      // without media: index positions, no rows
      rq::fill_chunk_media(nullptr, pos, C, kHidden, pos3.data(), nullptr, row0, runs);
      for (uint32_t i = 0; i < lead + C; ++i) {
        const uint32_t t = pos - lead + i;
        CHECK((P3{pos3[i * 3], pos3[i * 3 + 1], pos3[i * 3 + 2]}) == (P3{t, t, t}));
      }
      CHECK(runs.empty());
      ++checked;
    }

  // 3. a decode list may run only where every token of [from, to) and of its group before `from` is at t + shift
  for (uint32_t from = 0; from < 16; ++from)
    for (uint32_t to = from + 1; to <= 17; ++to) {
      const uint32_t lo = from / 4 * 4;
      // tokens 0..8 are not at t + shift (the text before the image at t, the image at its grid's), 3..8 have rows
      CHECK_EQ(rq::media_decodable(&m, from, to, kHidden), lo >= 9);
      CHECK(rq::media_decodable(nullptr, from, to, kHidden));
    }

  // 4. what set_media refuses
  runtime::PromptMedia bad = m;
  bad.rows[0].bf16 = bad.rows[0].bf16.first(bad.rows[0].bf16.size() - 1);
  expect_refusal(bad, "is not whole rows of 2");
  bad = m;
  bad.rows[0].bf16 = {};
  expect_refusal(bad, "is not whole rows of 2");
  bad = m;
  bad.rows.push_back({5, std::make_shared<const std::vector<uint16_t>>(kHidden, 1)});
  expect_refusal(bad, "overlap or are not ascending");
  bad = m;
  bad.rows[0].at = 8;
  expect_refusal(bad, "reaches past the positions' 13 tokens");
  std::printf("qwen4exp_media_host_test: %u chunks OK\n", checked);
  return 0;
}
