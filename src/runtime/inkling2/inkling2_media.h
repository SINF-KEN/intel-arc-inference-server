#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "runtime/prompt_media.h"

// A request's images (runtime::PromptMedia) as Inkling's prompt walks read them. Device-free.
//
// Inkling's text attention takes position_ids = arange (a relative-distance bias, no rotary axes), and the processor
// writes an image as image-token ids in the ordinary position stream: the images change the embedding rows and
// nothing else. Tokens [at, at + n) of each PromptMedia::Rows take its bf16 rows (the tower's features, already the
// width of the embedding norm's output) instead of the embedding gather's rows; PromptMedia::pos and shift (the Qwen
// family's rotary axes) have no meaning here, so a media that sets them is refused rather than ignored.
namespace runtime::inkling2 {

// what a request that sets media must keep true; throws naming what is wrong
inline void check_media(const PromptMedia& m, uint32_t hidden) {
  const auto bad = [](const std::string& what) {
    throw std::invalid_argument("runtime::inkling2::set_media: " + what);
  };
  if (!m.pos.empty() || m.shift != 0) bad("Inkling's positions are the token index: pos and shift must be empty");
  uint64_t end = 0;
  for (const PromptMedia::Rows& r : m.rows) {
    if (r.bf16.empty() || r.bf16.size() % hidden != 0)
      bad("a row block of " + std::to_string(r.bf16.size()) + " values is not whole rows of " + std::to_string(hidden));
    if (r.at < end) bad("the row blocks overlap or are not ascending");
    end = uint64_t(r.at) + r.bf16.size() / hidden;
  }
}

// the rows of `m`'s blocks among tokens [from, to): what a prompt pass over them stages (Engine::inject_media)
inline uint64_t media_rows(const PromptMedia* m, uint32_t from, uint32_t to, uint32_t hidden) {
  uint64_t n = 0;
  if (m != nullptr)
    for (const PromptMedia::Rows& r : m->rows) {
      const uint64_t a = std::max<uint64_t>(r.at, from), b = std::min<uint64_t>(r.at + r.bf16.size() / hidden, to);
      if (a < b) n += b - a;
    }
  return n;
}

}  // namespace runtime::inkling2
