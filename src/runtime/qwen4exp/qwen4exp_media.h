#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/prompt_media.h"

// A request's images (runtime::PromptMedia) as the qwen4exp prompt walks and decode lists read them. Device-free.
//
// **Positions.** Token t's three rotary positions: media->pos[t] inside the table, else t + shift on every axis; no
// media: t. The prompt pass reads them from host memory beside the chunk's ids - u32 [pos % kMediaBlock + C][3], the
// tokens from pos - pos % kMediaBlock (the indexer's group start before the chunk) to pos + C - 1 - and a decode list
// reads t + Control::rope_shift. A decode list's token is therefore roped right only where the token's positions are
// t + shift (decodable below); a compressed key is roped at its group's first token, so the group a decode starts in
// counts too.
//
// **Rows.** Tokens [at, at + n) of each PromptMedia::Rows take its bf16 rows instead of the embedding table's: a chunk
// stages the rows it overlaps (its row r at staging row row0 + r) and the walk copies them over the gathered x.
namespace runtime::qwen4exp {

inline constexpr uint32_t kMediaBlock = 4;   // the indexer's compressed block (kernels::qwen4exp::kBlock)

// One chunk's rows taken from the media: {first row, count}, ascending, in chunk rows.
using MediaRuns = std::vector<std::array<uint32_t, 2>>;

// what a request that sets media must keep true; throws naming what is wrong
inline void check_media(const PromptMedia& m, uint32_t hidden) {
  const auto bad = [](const std::string& what) {
    throw std::invalid_argument("runtime::qwen4exp::set_media: " + what);
  };
  uint64_t end = 0;
  for (const PromptMedia::Rows& r : m.rows) {
    if (r.bf16.empty() || r.bf16.size() % hidden != 0)
      bad("a row block of " + std::to_string(r.bf16.size()) + " values is not whole rows of " + std::to_string(hidden));
    if (r.at < end) bad("the row blocks overlap or are not ascending");
    end = uint64_t(r.at) + r.bf16.size() / hidden;
    if (end > m.pos.size()) bad("a row block reaches past the positions' " + std::to_string(m.pos.size()) + " tokens");
  }
}

// token t's three rotary positions
inline std::array<uint32_t, 3> media_position(const PromptMedia* m, uint32_t t) {
  if (!m) return {t, t, t};
  if (t < m->pos.size()) return m->pos[t];
  const uint32_t p = t + uint32_t(m->shift);
  return {p, p, p};
}

// a decode list (ingest, a prompt's last id fed through a step, a step past the prompt) ropes token t at t + shift and
// takes the embedding table's row: true when that is right for tokens [from, to) and for the group before `from`
inline bool media_decodable(const PromptMedia* m, uint32_t from, uint32_t to, uint32_t hidden) {
  if (!m) return true;
  const uint32_t lo = from / kMediaBlock * kMediaBlock;
  for (uint32_t t = lo; t < std::min<uint32_t>(to, uint32_t(m->pos.size())); ++t) {
    const uint32_t p = t + uint32_t(m->shift);
    if (m->pos[t] != std::array<uint32_t, 3>{p, p, p}) return false;
  }
  for (const PromptMedia::Rows& r : m->rows)
    if (from < r.at + r.bf16.size() / hidden && r.at < to) return false;
  return true;
}

// The chunk of C tokens at `pos`: its rotary positions into pos3 (u32 [pos % kMediaBlock + C][3]) and, where the media
// has rows over it, those rows into `stage` (bf16, the chunk's row r at row0 + r; null: the media has no rows) with
// their chunk rows in `runs`.
inline void fill_chunk_media(const PromptMedia* m, uint32_t pos, uint32_t C, uint32_t hidden, uint32_t* pos3,
                             uint16_t* stage, uint32_t row0, MediaRuns& runs) {
  const uint32_t lo = pos - pos % kMediaBlock;
  for (uint32_t t = lo; t < pos + C; ++t) {
    const std::array<uint32_t, 3> p = media_position(m, t);
    std::memcpy(pos3 + size_t(t - lo) * 3, p.data(), sizeof(p));
  }
  runs.clear();
  if (!m) return;
  for (const PromptMedia::Rows& r : m->rows) {
    const uint32_t n = uint32_t(r.bf16.size() / hidden);
    const uint32_t a = std::max(r.at, pos), b = std::min(r.at + n, pos + C);
    if (a >= b) continue;
    std::memcpy(stage + size_t(row0 + a - pos) * hidden, r.bf16.data() + size_t(a - r.at) * hidden,
                size_t(b - a) * hidden * 2);
    runs.push_back({a - pos, b - a});
  }
}

}  // namespace runtime::qwen4exp
